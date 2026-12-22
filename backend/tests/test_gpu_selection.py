"""多 GPU / 异构双卡选卡功能（GitHub Issue #10）单元测试"""
import base64
import unittest

from app.models.target import Target
from app.services.collectors import (
    detect_hardware,
    gpu_device_to_cuda_indices,
    list_gpu_devices,
    parse_llama_list_devices,
    resolve_selected_gpu,
    sanitize_gpu_device,
)
from app.services.engine_adapter import StartParams
from app.services.executor import ExecResult, Executor
from app.services.llama_cpp import LlamaCppAdapter
from app.services.tuner import _get_gpu_vram, _gpu_mem_used_gb, _parse_llama_cmdline
from app.services.vllm import VLLMAdapter


class FakeExecutor(Executor):
    """按命令关键词返回预设输出并记录全部执行过的命令。"""

    def __init__(self, routes: dict):
        self.routes = routes
        self.calls: list[str] = []

    def run(self, cmd: str, timeout: int = 15) -> ExecResult:
        self.calls.append(cmd)
        for key, res in self.routes.items():
            if key in cmd:
                if callable(res):
                    return res(cmd)
                return res
        return ExecResult(stdout="", stderr="", returncode=1)


VULKAN_DUAL_OUTPUT = """
ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = NVIDIA GeForce RTX 4090 (NVIDIA) | uma: 0 | fp16: 1
ggml_vulkan: 1 = AMD Radeon RX 7900 XT (AMD proprietary driver) | uma: 0 | fp16: 1
Available devices:
  Vulkan0: NVIDIA GeForce RTX 4090 (24564 MiB, 4096 MiB free)
  Vulkan1: AMD Radeon RX 7900 XT (20480 MiB, 19456 MiB free)
"""

CUDA_ONLY_OUTPUT = """
ggml_cuda_init: found 1 CUDA devices:
  Device 0: NVIDIA GeForce RTX 4090, compute capability 8.9, VMM: yes
Available devices:
  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 4096 MiB free)
"""

WMI_DUAL_OUTPUT = (
    "GPU0_NAME=NVIDIA GeForce RTX 4090\n"
    "GPU0_VENDOR=NVIDIA\n"
    "GPU0_DRIVER=32.0.15.6094\n"
    "GPU0_MEM=25769803776\n"
    "GPU1_NAME=AMD Radeon RX 7900 XT\n"
    "GPU1_VENDOR=Advanced Micro Devices, Inc.\n"
    "GPU1_DRIVER=31.0.24002.92\n"
    "GPU1_MEM=21474836480\n"
)


class TestGpuSelection(unittest.TestCase):
    def test_sanitize_and_cuda_indices(self):
        self.assertEqual(sanitize_gpu_device("Vulkan1"), "Vulkan1")
        self.assertEqual(sanitize_gpu_device(" CUDA0,CUDA1 "), "CUDA0,CUDA1")
        self.assertEqual(sanitize_gpu_device("ROCm0"), "ROCm0")
        # 拦截命令注入
        self.assertEqual(sanitize_gpu_device("Vulkan1; rm -rf /"), "")
        self.assertEqual(sanitize_gpu_device("CUDA0 && whoami"), "")
        self.assertEqual(sanitize_gpu_device("$(id)"), "")

        self.assertEqual(gpu_device_to_cuda_indices("CUDA1"), "1")
        self.assertEqual(gpu_device_to_cuda_indices("0,2"), "0,2")
        self.assertEqual(gpu_device_to_cuda_indices("cuda0,cuda1"), "0,1")
        # 非 CUDA 设备不应被误写入 CUDA_VISIBLE_DEVICES
        self.assertEqual(gpu_device_to_cuda_indices("Vulkan1"), "")
        self.assertEqual(gpu_device_to_cuda_indices("ROCm0"), "")

    def test_parse_llama_list_devices_dual_heterogeneous(self):
        devs = parse_llama_list_devices(VULKAN_DUAL_OUTPUT)
        self.assertEqual(len(devs), 2)
        self.assertEqual(devs[0]["id"], "Vulkan0")
        self.assertEqual(devs[0]["vendor"], "nvidia")
        self.assertEqual(devs[0]["total_memory_gb"], 24.0)
        self.assertEqual(devs[0]["free_memory_gb"], 4.0)

        self.assertEqual(devs[1]["id"], "Vulkan1")
        self.assertEqual(devs[1]["vendor"], "amd")
        self.assertEqual(devs[1]["name"], "AMD Radeon RX 7900 XT")
        self.assertEqual(devs[1]["total_memory_gb"], 20.0)
        self.assertEqual(devs[1]["free_memory_gb"], 19.0)
        self.assertTrue(devs[1]["selectable"])

    def test_list_gpu_devices_cuda_build_hints_amd_present(self):
        ex = FakeExecutor({
            "--list-devices": ExecResult(CUDA_ONLY_OUTPUT, "", 0),
            "Win32_VideoController": ExecResult(WMI_DUAL_OUTPUT, "", 0),
        })
        t = Target(os="windows", engine_type="llama_cpp", engine_path=r"C:\llama\llama-server.exe")
        res = list_gpu_devices(ex, t)
        self.assertTrue(res["ok"])
        self.assertEqual(res["source"], "llama-server")
        self.assertEqual([d["id"] for d in res["devices"]], ["CUDA0"])
        self.assertTrue(res["hint"], "检测到 CUDA 构建且本机存在 AMD 卡时必须给出切换后端提示")

    def test_list_gpu_devices_fallback_merges_nvidia_and_amd(self):
        # 引擎未装时，nvidia-smi 存在也不得屏蔽 Windows WMI 里的 AMD 卡
        ex = FakeExecutor({
            "nvidia-smi --query-gpu=index": ExecResult("0, NVIDIA GeForce RTX 4090, 24564, 4096\n", "", 0),
            "Win32_VideoController": ExecResult(WMI_DUAL_OUTPUT, "", 0),
        })
        t = Target(os="windows", engine_type="llama_cpp", engine_path="")
        res = list_gpu_devices(ex, t)
        vendors = [d["vendor"] for d in res["devices"]]
        self.assertIn("nvidia", vendors)
        self.assertIn("amd", vendors)
        self.assertEqual(len(res["devices"]), 2)
        self.assertTrue(res["hint"])

    def test_tuner_vram_and_used_isolated_to_selected_amd_gpu(self):
        # RTX 4090 (24GB) 正在跑 Stable Diffusion 占用 20GB；选中的 AMD Vulkan1 (20GB) 仅占 1GB
        ex = FakeExecutor({
            "--list-devices": ExecResult(VULKAN_DUAL_OUTPUT, "", 0),
            "nvidia-smi --query-gpu=memory.total": ExecResult("24564\n", "", 0),
            "nvidia-smi --query-gpu=memory.used": ExecResult("20480\n", "", 0),
        })
        t = Target(
            os="windows",
            engine_type="llama_cpp",
            engine_path=r"C:\llama\llama-server.exe",
            gpu_device="Vulkan1",
        )
        # 必须读到 AMD 卡的 20.0 GB 总显存和 1.0 GB 已用显存，绝不读 RTX 的 24 GB / 20 GB
        self.assertEqual(_get_gpu_vram(ex, t), 20.0)
        self.assertEqual(_gpu_mem_used_gb(ex, t), 1.0)
        self.assertFalse(any("nvidia-smi" in c for c in ex.calls))

        hw = detect_hardware(ex, t)
        self.assertEqual(hw["gpu"]["id"], "Vulkan1")
        self.assertEqual(hw["gpu"]["vendor"], "amd")
        self.assertEqual(hw["gpu"]["total_memory_gb"], 20.0)

    def test_tuner_vram_specific_cuda_index(self):
        ex = FakeExecutor({
            "--list-devices": ExecResult("", "unsupported", 1),
            "nvidia-smi -i 1 --query-gpu=memory.total": ExecResult("16384\n", "", 0),
            "nvidia-smi -i 1 --query-gpu=memory.used": ExecResult("2048\n", "", 0),
        })
        t = Target(os="linux", engine_type="llama_cpp", engine_path="/usr/bin/llama-server", gpu_device="CUDA1")
        self.assertEqual(_get_gpu_vram(ex, t), 16.0)
        self.assertEqual(_gpu_mem_used_gb(ex, t), 2.0)

    def test_llama_adapter_injects_device_windows_and_linux(self):
        # Linux 自动注入
        ex_linux = FakeExecutor({
            "pgrep": ExecResult("", "", 1),
            "nohup": ExecResult("", "", 0),
        })
        t_linux = Target(os="linux", engine_type="llama_cpp", engine_path="/usr/bin/llama-server", gpu_device="Vulkan1")
        ok, _ = LlamaCppAdapter(ex_linux, t_linux).start(StartParams(model_path="/models/a.gguf"))
        self.assertTrue(ok)
        nohup_cmd = [c for c in ex_linux.calls if "nohup" in c][0]
        self.assertIn("--device Vulkan1", nohup_cmd)

        # 用户已手写 --device 时不重复注入
        ex_override = FakeExecutor({
            "pgrep": ExecResult("", "", 1),
            "nohup": ExecResult("", "", 0),
        })
        LlamaCppAdapter(ex_override, t_linux).start(
            StartParams(model_path="/models/a.gguf", extra_args=["--device", "ROCm0", "--ctx-size", "8192"])
        )
        override_cmd = [c for c in ex_override.calls if "nohup" in c][0]
        self.assertIn("--device ROCm0", override_cmd)
        self.assertNotIn("Vulkan1", override_cmd)

        # Windows .bat base64 内容验证
        ex_win = FakeExecutor({
            "Win32_Process": ExecResult("", "", 0),
            "FromBase64String": ExecResult("", "", 0),
            "schtasks": ExecResult("", "", 0),
        })
        t_win = Target(os="windows", engine_type="llama_cpp", engine_path=r"C:\llama\llama-server.exe", gpu_device="Vulkan1")
        ok, _ = LlamaCppAdapter(ex_win, t_win).start(StartParams(model_path=r"D:\models\qwen.gguf"))
        self.assertTrue(ok)
        b64_cmd = [c for c in ex_win.calls if "FromBase64String" in c][0]
        b64_str = b64_cmd.split("FromBase64String('")[1].split("')")[0]
        bat = base64.b64decode(b64_str).decode("gbk")
        self.assertIn("--device Vulkan1", bat)

    def test_vllm_adapter_injects_cuda_visible_devices(self):
        ex = FakeExecutor({"nohup": ExecResult("", "", 0)})
        t = Target(os="linux", engine_type="vllm", engine_path="vllm", gpu_device="CUDA1")
        ok, _ = VLLMAdapter(ex, t).start(StartParams(model_path="Qwen/Qwen3-8B"))
        self.assertTrue(ok)
        self.assertIn("CUDA_VISIBLE_DEVICES=1 ", ex.calls[0])

    def test_legacy_target_compat_and_cmdline_parse(self):
        legacy = Target.from_dict({"conn_type": "local", "os": "windows", "name": "Old"})
        self.assertEqual(legacy.gpu_device, "")

        cfg = _parse_llama_cmdline("llama-server.exe -m model.gguf -dev Vulkan1 -ngl all -b 2048")
        self.assertEqual(cfg.get("device"), "Vulkan1")
        self.assertEqual(cfg.get("n-gpu-layers"), "all")


if __name__ == "__main__":
    unittest.main()
