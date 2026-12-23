import { createHash } from 'node:crypto'
import { readFileSync, realpathSync } from 'node:fs'
import { basename, isAbsolute, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setTimeout } from 'node:timers/promises'

const ASSET_DIRECTORY = fileURLToPath(new URL('../dist-assets/', import.meta.url))
const REQUIRED_SECRETS = ['CLOUDFLARE_ACCOUNT_ID', 'CLOUDFLARE_API_TOKEN', 'QINIU_ACCESS_KEY',
  'QINIU_SECRET_KEY', 'QINIU_BUCKET', 'VITE_ASSET_BASE_URL']
const CONTENT_TYPES = { '.onnx': 'application/octet-stream', '.wasm': 'application/wasm', '.mjs': 'text/javascript' }
const CACHE_CONTROL = 'public, max-age=31536000, immutable'
const NETWORK_ERRORS = {
  ENOTFOUND: '域名无法解析', EAI_AGAIN: '域名解析暂时失败',
  ECONNREFUSED: 'HTTPS 连接被拒绝', ECONNRESET: 'HTTPS 连接被重置',
  ETIMEDOUT: '连接超时', UND_ERR_CONNECT_TIMEOUT: 'HTTPS 连接超时',
  UND_ERR_HEADERS_TIMEOUT: '服务器响应超时', ERR_TLS_CERT_ALTNAME_INVALID: 'HTTPS 证书与域名不匹配',
  CERT_HAS_EXPIRED: 'HTTPS 证书过期', DEPTH_ZERO_SELF_SIGNED_CERT: 'HTTPS 证书不受信任',
  UNABLE_TO_VERIFY_LEAF_SIGNATURE: 'HTTPS 证书链验证失败',
  ERR_SSL_WRONG_VERSION_NUMBER: '服务器无法建立 HTTPS 连接',
}

export class DeploymentError extends Error {}

function httpsDirectory(value) {
  let url
  try { url = new URL(value.trim()) } catch { throw new DeploymentError('VITE_ASSET_BASE_URL 必须是完整的 HTTPS 资源目录地址。') }
  if (url.protocol !== 'https:' || url.username || url.password || url.search || url.hash) {
    throw new DeploymentError('VITE_ASSET_BASE_URL 必须使用 HTTPS，且不能含凭据、查询参数或片段。')
  }
  if (!url.pathname.endsWith('/')) url.pathname += '/'
  return url
}

export function checkDeploymentEnvironment(env) {
  const missing = REQUIRED_SECRETS.filter(name => !env[name]?.trim())
  if (missing.length) throw new DeploymentError(`缺少仓库 Secrets：${missing.join('、')}。`)
  httpsDirectory(env.VITE_ASSET_BASE_URL)
}

/** 七牛 ETag 按 4 MiB 分块计算；它与清单的 SHA-256 分别用于远端和本地校验。 */
export function qiniuEtag(source) {
  const blockSize = 4 * 1024 * 1024
  const hashes = []
  for (let offset = 0; offset < source.length; offset += blockSize) {
    hashes.push(createHash('sha1').update(source.subarray(offset, offset + blockSize)).digest())
  }
  if (!hashes.length) hashes.push(createHash('sha1').digest())
  const digest = hashes.length === 1 ? hashes[0] : createHash('sha1').update(Buffer.concat(hashes)).digest()
  return Buffer.concat([Buffer.from([hashes.length === 1 ? 0x16 : 0x96]), digest]).toString('base64url')
}

/** 先验证整份清单，确保错误模型、越界路径或地址不匹配不会触发任何上传。 */
export function loadUploadManifest(directory, assetBaseUrl) {
  const base = httpsDirectory(assetBaseUrl)
  const root = realpathSync(directory)
  const manifest = JSON.parse(readFileSync(join(root, 'upload-manifest.json'), 'utf8'))
  if (manifest.schema_version !== 1 || manifest.asset_base_url !== base.href
    || !Array.isArray(manifest.files) || !manifest.files.length) {
    throw new DeploymentError('上传清单与当前 HTTPS 资源地址不匹配，请重新构建。')
  }
  const names = new Set()
  const files = manifest.files.map(file => {
    if (typeof file.file_name !== 'string' || !/^(models|ort-runtime)\/[a-zA-Z0-9_./-]+\.(onnx|wasm|mjs)$/.test(file.file_name)
      || file.file_name.split('/').some(segment => !segment || segment === '.' || segment === '..')) {
      throw new DeploymentError('上传清单包含无效的模型或运行文件路径。')
    }
    const localPath = realpathSync(resolve(root, file.file_name))
    const localRelative = relative(root, localPath)
    const url = new URL(file.file_name, base)
    const type = CONTENT_TYPES[file.file_name.slice(file.file_name.lastIndexOf('.'))]
    if (localRelative.startsWith('..') || isAbsolute(localRelative) || names.has(file.file_name)
      || file.url !== url.href || file.key !== decodeURIComponent(url.pathname.slice(1))
      || file.content_type !== type || file.cache_control !== CACHE_CONTROL
      || !Number.isSafeInteger(file.size_bytes) || file.size_bytes <= 0 || !/^[a-f0-9]{64}$/.test(file.sha256)) {
      throw new DeploymentError('上传清单的对象名、地址、内容类型或校验字段无效。')
    }
    names.add(file.file_name)
    const source = readFileSync(localPath)
    if (source.length !== file.size_bytes || createHash('sha256').update(source).digest('hex') !== file.sha256) {
      throw new DeploymentError(`本地文件大小或 SHA-256 不符：${file.file_name}。`)
    }
    return { ...file, localPath, etag: qiniuEtag(source) }
  })
  if (manifest.total_size_bytes !== files.reduce((sum, file) => sum + file.size_bytes, 0)) {
    throw new DeploymentError('上传清单的总大小不一致。')
  }
  return files
}

export async function createQiniuClient(env) {
  for (const name of ['QINIU_ACCESS_KEY', 'QINIU_SECRET_KEY', 'QINIU_BUCKET']) {
    if (!env[name]?.trim()) throw new DeploymentError(`缺少仓库 Secret：${name}。`)
  }
  const { default: qiniu } = await import('qiniu')
  const bucket = env.QINIU_BUCKET.trim()
  if (/[:/\s]/.test(bucket)) throw new DeploymentError('QINIU_BUCKET 空间名格式无效。')
  const mac = new qiniu.auth.digest.Mac(env.QINIU_ACCESS_KEY.trim(), env.QINIU_SECRET_KEY.trim())
  const config = new qiniu.conf.Config({ useHttpsDomain: true })
  const manager = new qiniu.rs.BucketManager(mac, config)
  const uploader = new qiniu.form_up.FormUploader(config)

  async function request(operation, label, allowed = [200]) {
    let result
    try { result = await operation() } catch { throw new DeploymentError(`七牛${label}失败，请检查凭据、空间和网络。`) }
    if (!allowed.includes(result.resp.statusCode)) {
      throw new DeploymentError(`七牛${label}失败（HTTP ${result.resp.statusCode}），请检查权限和空间设置。`)
    }
    return result
  }

  return {
    async stat(key) {
      const result = await request(() => manager.stat(bucket, key), '资源查询', [200, 612])
      return result.resp.statusCode === 612 ? null : result.data
    },
    async upload(file) {
      // 凭证只允许本对象新增；并发上传导致对象已存在时，交给后续 stat 校验。
      const policy = new qiniu.rs.PutPolicy({ scope: `${bucket}:${file.key}`, insertOnly: 1,
        expires: 600, fsizeLimit: file.size_bytes })
      const token = policy.uploadToken(mac)
      const extra = new qiniu.form_up.PutExtra(basename(file.file_name), {}, file.content_type)
      await request(() => uploader.putFile(token, file.key, file.localPath, extra), '文件上传', [200, 614])
    },
    async metadata(file, remote) {
      if (remote.mimeType !== file.content_type) {
        await request(() => manager.changeMime(bucket, file.key, file.content_type), '内容类型设置')
      }
      await request(() => manager.changeHeaders(bucket, file.key, { 'Cache-Control': file.cache_control }), '缓存设置')
    },
  }
}

export async function verifyPublicAssets(files, { fetchImpl = fetch, origin, delay = setTimeout } = {}) {
  let probeOrigin = 'https://example.com'
  if (origin?.trim()) {
    let url
    try { url = new URL(origin.trim()) } catch { throw new DeploymentError('CLOUDFLARE_SITE_ORIGIN 必须是 HTTPS 站点来源。') }
    if (url.protocol !== 'https:' || url.username || url.password || url.search || url.hash || url.pathname !== '/') {
      throw new DeploymentError('CLOUDFLARE_SITE_ORIGIN 必须是没有路径或凭据的 HTTPS 站点来源。')
    }
    probeOrigin = url.origin
  }
  for (const file of files) {
    let response
    let networkFailure = '网络错误'
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        response = await fetchImpl(file.url, { method: 'HEAD', headers: { Origin: probeOrigin, Referer: `${probeOrigin}/` },
          redirect: 'manual', signal: AbortSignal.timeout(30_000) })
      } catch (error) {
        response = undefined
        // 仅输出预定义类别，不输出可能包含 Secret 地址或请求头的原始网络错误。
        const code = error.cause?.code ?? error.code
        networkFailure = Object.hasOwn(NETWORK_ERRORS, code) ? `${NETWORK_ERRORS[code]}（${code}）`
          : error.name === 'TimeoutError' ? '公开 HTTPS 请求超时' : '网络错误'
      }
      if (response && response.status !== 404 && response.status < 500) break
      if (attempt < 2) await delay(2000 * (attempt + 1))
    }
    if (!response?.ok) throw new DeploymentError(`公开资源核验失败：${file.file_name}（${response ? `HTTP ${response.status}` : networkFailure}）。`)
    const allowedOrigin = response.headers.get('access-control-allow-origin')
    if (allowedOrigin !== '*' && !(origin && allowedOrigin === probeOrigin)) {
      throw new DeploymentError('资源未允许网页跨域访问。请允许 *，或设置 CLOUDFLARE_SITE_ORIGIN 并允许该来源。')
    }
    const type = response.headers.get('content-type')?.split(';')[0].trim().toLowerCase()
    if (type !== file.content_type && !(file.content_type === 'text/javascript' && type === 'application/javascript')) {
      throw new DeploymentError(`公开资源的 Content-Type 不正确：${file.file_name}。`)
    }
    const length = response.headers.get('content-length')
    if (length !== null && !response.headers.has('content-encoding') && Number(length) !== file.size_bytes) {
      throw new DeploymentError(`公开资源大小不一致：${file.file_name}。`)
    }
    const cache = response.headers.get('cache-control') ?? ''
    if (!cache.includes('max-age=31536000') || !cache.includes('immutable')) {
      throw new DeploymentError(`公开资源的缓存设置不正确：${file.file_name}。请检查 CDN 缓存或响应头设置。`)
    }
  }
}

export async function uploadAndVerify(files, client, options = {}) {
  const result = { uploaded: 0, skipped: 0, verified: 0 }
  for (const file of files) {
    let remote = await client.stat(file.key)
    if (!remote) {
      await client.upload(file)
      remote = await client.stat(file.key)
      result.uploaded++
    } else result.skipped++
    if (!remote || remote.fsize !== file.size_bytes || remote.hash !== file.etag) {
      throw new DeploymentError(`远端对象大小或 ETag 不一致，停止发布且不覆盖：${file.file_name}。`)
    }
    await client.metadata(file, remote)
  }
  await verifyPublicAssets(files, options)
  result.verified = files.length
  return result
}

async function main() {
  const args = process.argv.slice(2)
  if (args.length > 1 || args.some(arg => !['--check-env', '--dry-run'].includes(arg))) {
    throw new DeploymentError('仅支持 --check-env 或 --dry-run 参数。')
  }
  if (args.includes('--check-env')) {
    checkDeploymentEnvironment(process.env)
    console.log('六项部署 Secrets 已配置，资源地址通过 HTTPS 检查。')
    return
  }
  const files = loadUploadManifest(ASSET_DIRECTORY, process.env.VITE_ASSET_BASE_URL ?? '')
  if (args.includes('--dry-run')) {
    console.log(`本地上传清单验证通过：${files.length} 个文件；未连接云服务。`)
    return
  }
  const client = await createQiniuClient(process.env)
  const result = await uploadAndVerify(files, client, { origin: process.env.CLOUDFLARE_SITE_ORIGIN })
  console.log(`七牛资源核验完成：上传 ${result.uploaded}、跳过 ${result.skipped}、验证 ${result.verified}。`)
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    // 不输出 SDK 原始错误、签名、请求头或 Secrets 的值。
    console.error(error instanceof DeploymentError ? error.message : '上传流程失败，请检查构建清单、文件和运行环境。')
    process.exitCode = 1
  })
}
