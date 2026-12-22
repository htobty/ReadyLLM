import { useState, useEffect, useRef } from 'react'
import { IconAlert, IconCheck, IconX } from '../components/Icons'
import { useI18n } from '../i18n/I18nContext'

const EMPTY = {
  conn_type: 'local',
  os: 'windows',
  name: '',
  host: '',
  port: 22,
  user: '',
  auth_type: 'key',
  key_path: '',
  password: '',
  engine_type: 'llama_cpp',
  engine_path: '',
  models_dir: '',
  service_port: 8080,
  // llama.cpp 的 GPU 后端：auto 按显卡自动选（NVIDIA→CUDA、AMD/Intel→Vulkan）
  llama_backend: 'auto',
  // 指定 GPU 设备（多卡/异构双卡场景，如 Vulkan1 / ROCm0 / CUDA0 / 0）；空串表示自动
  gpu_device: '',
}

const OS_OPTIONS = [
  ['windows', 'Windows'],
  ['macos', 'macOS'],
  ['linux', 'Linux'],
]

const OS_LABEL = { windows: 'Windows', macos: 'macOS', linux: 'Linux' }

// llama.cpp 各系统的可执行文件路径示例
function llamaPlaceholder(os) {
  if (os === 'windows') return 'C:\\llama\\llama-server.exe'
  if (os === 'macos') return '/opt/homebrew/bin/llama-server'
  return '/usr/local/bin/llama-server'
}
// 引擎路径占位提示：vLLM / SGLang 用命令名，llama.cpp 用完整路径
function enginePlaceholder(engineType, os, t) {
  if (engineType === 'vllm') return t('settings.vllmPlaceholder')
  if (engineType === 'sglang') return t('settings.sglangPlaceholder')
  return llamaPlaceholder(os)
}
// 引擎元信息文案：优先取当前语言的 engine.<type>.<field>，未命中键则回退后端下发值
// （t() 缺键时原样返回 key，据此判断是否命中）
function engineText(engineType, field, t, fallback = '') {
  if (!engineType) return fallback
  const key = `engine.${engineType}.${field}`
  const s = t(key)
  return s === key ? fallback : s
}
function modelsPlaceholder(os) {
  if (os === 'windows') return 'D:\\models'
  if (os === 'macos') return '~/models'
  return '/home/user/models'
}

function Field({ label, children, hint }) {
  return (
    <div className="mb-4">
      <label className="block text-sm text-gray mb-1">{label}</label>
      {children}
      {hint && <div className="text-xs text-gray/70 mt-1">{hint}</div>}
    </div>
  )
}

const inputCls =
  'w-full bg-bg border border-gray/40 rounded-lg px-3 py-2 text-fg focus:border-blue outline-none'

function SegButtons({ value, options, onChange }) {
  return (
    <div className="flex gap-3">
      {options.map(([v, l]) => (
        <button
          key={v}
          onClick={() => onChange(v)}
          className={`flex-1 py-2 rounded-lg border transition ${
            value === v ? 'border-blue bg-blue/20 text-blue' : 'border-gray/40 text-fg/70'
          }`}
        >
          {l}
        </button>
      ))}
    </div>
  )
}

export default function Settings({ targets, onSaved, onChanged }) {
  const { t } = useI18n()
  const [form, setForm] = useState(EMPTY)
  const [testing, setTesting] = useState(false)
  const [testResult, setTestResult] = useState(null)
  const [localOs, setLocalOs] = useState('')
  const [engines, setEngines] = useState([])
  // 多卡/异构双卡 GPU 设备探测列表（支持保存前探测）
  const [gpuDevices, setGpuDevices] = useState([])
  const [detectingGpus, setDetectingGpus] = useState(false)
  const [gpuHint, setGpuHint] = useState('')
  const [gpuMsg, setGpuMsg] = useState('')

  function set(k, v) {
    setForm(f => ({ ...f, [k]: v }))
  }

  const isRemote = form.conn_type === 'ssh'
  // 当前引擎元信息（来自后端单一数据源）
  const curEngine = engines.find(e => e.type === form.engine_type)
  // 该引擎是否不支持当前目标 OS（如 vLLM + Windows）
  const engineOsUnsupported =
    curEngine && curEngine.supported_os && !curEngine.supported_os.includes(form.os)

  // 拉取本机操作系统，本机模式下自动识别，无需用户手选
  useEffect(() => {
    fetch('/api/target/local-os')
      .then(r => r.json())
      .then(d => {
        if (d.os) {
          setLocalOs(d.os)
          setForm(f => (f.conn_type === 'local' ? { ...f, os: d.os } : f))
        }
      })
      .catch(() => {})
    // 拉取可用引擎元信息
    fetch('/api/target/engines')
      .then(r => r.json())
      .then(d => setEngines(d.engines || []))
      .catch(() => {})
  }, [])

  // 切换连接方式时同步 OS：本机->用识别值，远程->保留/默认
  function switchConn(v) {
    setForm(f => ({ ...f, conn_type: v, os: v === 'local' && localOs ? localOs : f.os }))
  }

  // 选中一台已保存的机器：整份回填表单并带上 id，保存时走更新而不是新增
  function edit(tg) {
    setForm({ ...EMPTY, ...tg, password: '', id: tg.id })
    setTestResult(null)
    setGpuDevices([]); setGpuHint(''); setGpuMsg('')
  }

  // 清空表单，回到「新增一台机器」
  function reset() {
    setForm({ ...EMPTY })
    setTestResult(null)
    setGpuDevices([]); setGpuHint(''); setGpuMsg('')
  }

  async function detectGpus() {
    setDetectingGpus(true)
    setGpuHint('')
    setGpuMsg('')
    try {
      const res = await fetch('/api/target/devices', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(form),
      })
      const d = await res.json()
      const list = d.devices || []
      setGpuDevices(list)
      setGpuHint(d.hint || '')
      if (!d.ok) setGpuMsg(d.message || t('settings.gpuDetectFail'))
      else if (list.length === 0) setGpuMsg(t('settings.gpuDetectEmpty'))
    } catch (e) {
      setGpuMsg(String(e))
    } finally {
      setDetectingGpus(false)
    }
  }

  async function test() {
    setTesting(true)
    setTestResult(null)
    try {
      const res = await fetch('/api/target/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(form),
      })
      setTestResult(await res.json())
    } catch (e) {
      setTestResult({ ok: false, message: String(e) })
    } finally {
      setTesting(false)
    }
  }

  async function save() {
    const res = await fetch('/api/target', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(form),
    })
    const d = await res.json()
    if (d.ok) {
      // 记住后端返回的 id：新增之后再点保存，走的是更新同一台机器
      if (d.id) setForm(f => ({ ...f, id: d.id }))
      if (onSaved) onSaved(d.targets)
      setTestResult(null)
    }
  }

  return (
    <div className="max-w-2xl">
      <h1 className="text-2xl font-bold mb-2">{t('settings.title')}</h1>
      <p className="text-gray text-sm mb-6">
        {t('settings.subtitle')}
      </p>

      {/* 已保存的机器：点一下整份回填表单（带上 id），改完保存是更新而不是新增 */}
      {targets?.length > 0 && (
        <div className="mb-4">
          <div className="text-sm text-gray mb-2">{t('settings.savedTargets')}</div>
          <div className="flex flex-wrap gap-2">
            {targets.map(tg => (
              <button
                key={tg.id}
                onClick={() => edit(tg)}
                className={`px-3 py-1.5 rounded-lg border text-sm transition ${
                  form.id === tg.id
                    ? 'border-blue bg-blue/20 text-blue'
                    : 'border-gray/40 text-fg/70 hover:border-blue/60'
                }`}
              >
                {tg.name || t('settings.defaultName')}
                <span className="ml-2 text-xs text-gray">
                  {tg.conn_type === 'ssh' ? tg.host : t('settings.local')}
                </span>
              </button>
            ))}
            <button
              onClick={reset}
              className={`px-3 py-1.5 rounded-lg border border-dashed text-sm transition ${
                form.id
                  ? 'border-gray/40 text-gray hover:text-fg'
                  : 'border-blue bg-blue/20 text-blue'
              }`}
            >
              + {t('settings.newTarget')}
            </button>
          </div>
        </div>
      )}

      <div className="bg-card rounded-xl p-6 border border-gray/30">
        <Field label={t('settings.name')}>
          <input className={inputCls} placeholder={t('settings.defaultName')} value={form.name} onChange={e => set('name', e.target.value)} />
        </Field>

        <Field label={t('settings.conn')}>
          <SegButtons value={form.conn_type} options={[['local', t('settings.local')], ['ssh', t('settings.ssh')]]} onChange={switchConn} />
        </Field>

        <Field label={t('settings.os')}>
          {form.conn_type === 'local' ? (
            <div className="flex items-center gap-2 py-2 px-3 rounded-lg bg-bg border border-gray/40">
              <span className="w-2 h-2 rounded-full bg-green" />
              <span className="text-fg">
                {localOs ? OS_LABEL[localOs] : t('settings.detecting')}
                <span className="text-gray text-xs ml-2">{t('settings.autoDetected')}</span>
              </span>
            </div>
          ) : (
            <SegButtons value={form.os} options={OS_OPTIONS} onChange={v => set('os', v)} />
          )}
        </Field>

        {isRemote && (
          <div className="border-l-2 border-blue/40 pl-4 my-4">
            <Field label={t('settings.host')}>
              <input className={inputCls} placeholder="192.168.1.100" value={form.host} onChange={e => set('host', e.target.value)} />
            </Field>
            <div className="grid grid-cols-2 gap-4">
              <Field label={t('settings.sshPort')}>
                <input type="number" className={inputCls} value={form.port} onChange={e => set('port', +e.target.value)} />
              </Field>
              <Field label={t('settings.user')}>
                <input className={inputCls} value={form.user} onChange={e => set('user', e.target.value)} />
              </Field>
            </div>
            <Field label={t('settings.auth')}>
              <SegButtons value={form.auth_type} options={[['key', t('settings.key')], ['password', t('settings.password')]]} onChange={v => set('auth_type', v)} />
            </Field>
            {form.auth_type === 'key' ? (
              <Field label={t('settings.keyPath')} hint={t('settings.keyPathHint')}>
                <input className={inputCls} placeholder="~/.ssh/id_rsa" value={form.key_path} onChange={e => set('key_path', e.target.value)} />
              </Field>
            ) : (
              <Field label={t('settings.password')}>
                <input type="password" className={inputCls} value={form.password} onChange={e => set('password', e.target.value)} />
              </Field>
            )}
          </div>
        )}

        <Field label={t('settings.engine')}>
          <SegButtons
            value={form.engine_type}
            options={
              engines.length > 0
                ? engines.map(e => [e.type, e.label])
                : [['llama_cpp', 'llama.cpp'], ['vllm', 'vLLM']]
            }
            onChange={v => set('engine_type', v)}
          />
          {engineText(form.engine_type, 'desc', t, curEngine?.desc) && (
            <div className="text-xs text-gray/70 mt-2">
              {engineText(form.engine_type, 'desc', t, curEngine?.desc)}
            </div>
          )}
        </Field>

        {/* llama.cpp 后端：决定一键安装下载哪个官方构建。macOS 只有 Metal，不显示 */}
        {form.engine_type === 'llama_cpp' && form.os !== 'macos' && (
          <Field label={t('settings.llamaBackend')} hint={t('settings.llamaBackendHint')}>
            <SegButtons
              value={form.llama_backend}
              options={[
                ['auto', t('settings.backendAuto')],
                ['cuda', 'CUDA'],
                ['rocm', 'ROCm'],
                ['vulkan', 'Vulkan'],
                ['cpu', 'CPU'],
              ]}
              onChange={v => set('llama_backend', v)}
            />
          </Field>
        )}

        {engineOsUnsupported && (
          <div className="mb-4 p-3 rounded-lg bg-yellow/10 text-yellow text-sm border border-yellow/30 flex items-start gap-2">
            <span className="mt-0.5 shrink-0"><IconAlert size={15} /></span>
            <span>{engineText(form.engine_type, 'windowsNote', t, curEngine?.windows_note) || t('settings.engineUnsupported', { os: OS_LABEL[form.os] })}</span>
          </div>
        )}

        <Field
          label={
            form.engine_type === 'vllm'
              ? t('settings.vllmPath')
              : form.engine_type === 'sglang'
                ? t('settings.sglangPath')
                : t('settings.enginePath')
          }
          hint={
            form.engine_type === 'vllm'
              ? t('settings.vllmPathHint')
              : form.engine_type === 'sglang'
                ? t('settings.sglangPathHint')
                : t('settings.enginePathHint')
          }
        >
          <input
            className={inputCls}
            placeholder={enginePlaceholder(form.engine_type, form.os, t)}
            value={form.engine_path}
            onChange={e => set('engine_path', e.target.value)}
          />
        </Field>

        {(form.engine_type === 'llama_cpp' || form.engine_type === 'vllm') && (
          <Field label={t('settings.gpuDevice')} hint={t('settings.gpuDeviceHint')}>
            <div className="flex gap-2">
              <input
                className={inputCls}
                placeholder={
                  form.engine_type === 'vllm'
                    ? t('settings.gpuPlaceholderVllm')
                    : t('settings.gpuPlaceholder')
                }
                value={form.gpu_device || ''}
                onChange={e => set('gpu_device', e.target.value)}
              />
              <button
                type="button"
                onClick={detectGpus}
                disabled={detectingGpus}
                className="px-3 py-2 rounded-lg border border-blue/50 text-blue text-xs font-semibold whitespace-nowrap hover:bg-blue/10 disabled:opacity-40 transition"
              >
                {detectingGpus ? t('settings.gpuDetecting') : t('settings.gpuDetect')}
              </button>
            </div>
            {gpuDevices.length > 0 && (
              <div className="flex flex-wrap gap-1.5 mt-2">
                <button
                  type="button"
                  onClick={() => set('gpu_device', '')}
                  className={`px-2.5 py-1 rounded text-xs border transition ${
                    !(form.gpu_device || '')
                      ? 'border-blue bg-blue/20 text-blue'
                      : 'border-gray/40 text-gray hover:bg-gray/10'
                  }`}
                >
                  {t('settings.gpuAuto')}
                </button>
                {gpuDevices.map(dev => {
                  const active = (form.gpu_device || '').toLowerCase() === (dev.id || '').toLowerCase()
                  const vram = dev.total_memory_gb > 0 ? ` (${dev.total_memory_gb}G)` : ''
                  return (
                    <button
                      key={`${dev.source}-${dev.id}-${dev.name}`}
                      type="button"
                      disabled={dev.selectable === false}
                      onClick={() => set('gpu_device', dev.id)}
                      className={`px-2.5 py-1 rounded text-xs border transition text-left ${
                        dev.selectable === false
                          ? 'border-gray/25 text-gray/50 cursor-not-allowed'
                          : active
                            ? 'border-blue bg-blue/20 text-blue'
                            : 'border-gray/40 text-fg/85 hover:bg-gray/10'
                      }`}
                    >
                      <span className="font-mono font-semibold">{dev.id}</span> · {dev.name}{vram}
                    </button>
                  )
                })}
              </div>
            )}
            {gpuHint && (
              <div className="mt-2 p-2.5 rounded-lg bg-yellow/10 text-yellow text-xs border border-yellow/30 flex items-start gap-1.5">
                <span className="mt-0.5 shrink-0"><IconAlert size={13} /></span>
                <span>{gpuHint}</span>
              </div>
            )}
            {gpuMsg && (
              <div className="mt-1.5 text-xs text-gray">{gpuMsg}</div>
            )}
          </Field>
        )}

        <Field
          label={t('settings.modelsDir')}
          hint={
            form.engine_type === 'vllm'
              ? t('settings.modelsDirVllm')
              : form.engine_type === 'sglang'
                ? t('settings.modelsDirSglang')
                : t('settings.modelsDirLlama')
          }
        >
          <input
            className={inputCls}
            placeholder={modelsPlaceholder(form.os)}
            value={form.models_dir}
            onChange={e => set('models_dir', e.target.value)}
          />
        </Field>

        <Field label={t('settings.servicePort')} hint={t('settings.servicePortHint')}>
          <input type="number" className={inputCls} value={form.service_port} onChange={e => set('service_port', +e.target.value)} />
        </Field>

        <div className="flex gap-3 mt-6">
          <button
            onClick={test}
            disabled={testing}
            className="flex-1 py-2 rounded-lg border border-blue text-blue font-semibold disabled:opacity-40 hover:bg-blue/10 transition"
          >
            {testing ? t('settings.testing') : t('settings.testConn')}
          </button>
          <button
            onClick={save}
            className="flex-1 py-2 rounded-lg bg-green text-bg font-bold hover:opacity-90 transition"
          >
            {t('settings.save')}
          </button>
        </div>

        {testResult && (
          <div className={`mt-4 p-3 rounded-lg text-sm ${testResult.ok ? 'bg-green/10 text-green' : 'bg-red/10 text-red'}`}>
            <div className="font-semibold mb-1 inline-flex items-center gap-1.5">{testResult.ok ? <><IconCheck size={15} />{t('settings.connOk')}</> : <><IconX size={15} />{t('settings.connFail')}</>}</div>
            <div>{testResult.message}</div>
            {testResult.hardware?.gpu && (
              <div className="mt-2 text-fg/80">
                GPU: {testResult.hardware.gpu.name} ({testResult.hardware.gpu.total_memory_gb}G) ·
                {t('settings.memory')} {testResult.hardware.memory?.total_gb}G
                {['amd', 'intel', 'other'].includes(testResult.hardware.gpu.vendor) && (
                  <div className="mt-1 text-yellow/90">{t('settings.gpuNonNvidia')}</div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* 引擎安装面板 */}
      {targets?.length > 0 && (
        <div className="mt-8">
          <h2 className="text-xl font-bold mb-2">{t('settings.engines')}</h2>
          <p className="text-gray text-sm mb-4">
            {t('settings.enginesHint')}
          </p>
          <div className="space-y-3">
            {targets.map(tg => (
              <EngineRow key={tg.id} target={tg} onChanged={onChanged} />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function EngineRow({ target, onChanged }) {
  const { t } = useI18n()
  const [state, setState] = useState('checking') // checking | installed | missing | installing
  const [engine, setEngine] = useState(null)
  const [logs, setLogs] = useState([])
  const [showLogs, setShowLogs] = useState(false)
  const pollRef = useRef(null)

  async function check() {
    setState('checking')
    try {
      const res = await fetch(`/api/target/${target.id}/engine`)
      const d = await res.json()
      setEngine(d)
      setState(d.installed ? 'installed' : 'missing')
    } catch {
      setState('missing')
    }
  }

  useEffect(() => {
    check()
    return () => clearInterval(pollRef.current)
  }, [target.id])

  async function install() {
    setState('installing')
    setLogs([])
    setShowLogs(true)
    const res = await fetch('/api/target/install-engine', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target_id: target.id }),
    })
    const d = await res.json()
    if (!d.ok) {
      setLogs([{ t: '--:--:--', msg: d.message || t('settings.installFail') }])
      setState('missing')
      return
    }
    const jobId = d.job_id
    pollRef.current = setInterval(async () => {
      const sr = await fetch(`/api/target/install-status/${jobId}`)
      const job = await sr.json()
      setLogs(job.logs || [])
      if (job.status === 'success') {
        clearInterval(pollRef.current)
        setEngine({ installed: true, path: job.engine_path, version: '' })
        setState('installed')
        if (onChanged) onChanged()
      } else if (job.status === 'failed') {
        clearInterval(pollRef.current)
        setState('missing')
      }
    }, 2000)
  }

  const badge = {
    checking: { text: t('settings.badge.checking'), cls: 'bg-gray/20 text-gray' },
    installed: { text: t('settings.badge.installed'), cls: 'bg-green/20 text-green' },
    missing: { text: t('settings.badge.missing'), cls: 'bg-yellow/20 text-yellow' },
    installing: { text: t('settings.badge.installing'), cls: 'bg-blue/20 text-blue' },
  }[state]

  return (
    <div className="bg-card rounded-xl p-4 border border-gray/30">
      <div className="flex items-center justify-between">
        <div>
          <div className="font-semibold">
            {target.name}
            <span className="ml-2 text-xs px-2 py-0.5 rounded bg-blue/15 text-blue font-normal">
              {target.engine_type === 'vllm' ? 'vLLM' : 'llama.cpp'}
            </span>
          </div>
          <div className="text-xs text-gray">
            {target.os} · {target.conn_type === 'ssh' ? target.host : t('settings.local')}
            {engine?.version && <span className="ml-2 text-green">{engine.version}</span>}
          </div>
        </div>
        <div className="flex items-center gap-3">
          <span className={`text-xs px-2 py-1 rounded-full ${badge.cls}`}>{badge.text}</span>
          {state === 'missing' && (
            <button
              onClick={install}
              className="bg-blue text-bg text-sm font-semibold px-4 py-1.5 rounded-lg hover:opacity-90 transition"
            >
              {t('settings.install')}
            </button>
          )}
          {state === 'installed' && (
            <button onClick={check} className="text-gray text-sm hover:text-fg transition">{t('settings.recheck')}</button>
          )}
        </div>
      </div>

      {engine?.installed && engine.path && (
        <div className="text-xs text-gray/70 mt-2 truncate">{t('settings.path')} {engine.path}</div>
      )}

      {(showLogs && logs.length > 0) && (
        <div className="mt-3">
          <button onClick={() => setShowLogs(s => !s)} className="text-xs text-gray mb-1">
            {showLogs ? t('settings.hideLogs') : t('settings.showLogs')}
          </button>
          <div className="bg-bg rounded-lg p-3 max-h-48 overflow-auto font-mono text-xs text-fg/80 space-y-0.5">
            {logs.map((l, i) => (
              <div key={i}><span className="text-gray/50">[{l.t}]</span> {l.msg}</div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
