import assert from 'node:assert/strict'
import test from 'node:test'
import {
  cameraStorageMessage,
  clearCameraRecords,
  completedCameraPhoto,
  deleteCameraRecord,
  listCameraRecords,
  readCameraPhoto,
  saveCameraEntry,
} from '../src/lib/cameraHistory.ts'

function prediction(images = {}) {
  return {
    request_id: 'camera-request', model_id: 'unified_onnx', model_label: '三分类模型',
    image_width: 640, image_height: 360, bbox_format: 'xyxy',
    bbox_coordinate_space: 'original_image_pixels', device: 'wasm',
    detections: [{ class_id: 0, class_name: 'with_mask', label_zh: '已佩戴口罩', confidence: 0.9, bbox: [10, 20, 80, 90] }],
    summary: { total: 1, with_mask: 1, without_mask: 0, mask_weared_incorrect: 0 },
    parameters: { confidence: 0.25, iou: 0.45, input_size: 640 },
    original: null, annotation: null, ...images,
  }
}

function photo() {
  return { id: 'camera-photo', frame: new Blob(['captured jpeg'], { type: 'image/jpeg' }),
    result: null, original: null, annotation: null }
}

test('保存检测结果时保留原照片和检测数据，将两张 PNG 转为可持久保存的 Blob', async () => {
  const originalBytes = Uint8Array.from([137, 80, 78, 71, 0, 255])
  const annotationBytes = Uint8Array.from([137, 80, 78, 71, 255, 0])
  const original = { mime_type: 'image/png', filename: 'original.png',
    data_url: 'data:image/png;base64,' + Buffer.from(originalBytes).toString('base64') }
  const annotation = { mime_type: 'image/png', filename: 'annotation.png',
    data_url: 'data:image/png;base64,' + Buffer.from(annotationBytes).toString('base64') }
  const frame = photo()
  const detected = prediction({ original, annotation })
  const saved = completedCameraPhoto(frame, detected)
  const { original: _original, annotation: _annotation, ...metadata } = detected

  assert.equal(saved.id, frame.id)
  assert.equal(saved.frame, frame.frame)
  assert.deepEqual(saved.result, metadata)
  assert.equal(saved.original.filename, 'original.png')
  assert.equal(saved.annotation.filename, 'annotation.png')
  assert.equal(saved.original.blob.type, 'image/png')
  assert.equal(saved.annotation.blob.type, 'image/png')
  assert.deepEqual(new Uint8Array(await saved.original.blob.arrayBuffer()), originalBytes)
  assert.deepEqual(new Uint8Array(await saved.annotation.blob.arrayBuffer()), annotationBytes)
  assert.equal(frame.result, null)
})

test('未检出目标且没有标注图时仍保留原照片和空检测结果', () => {
  const frame = photo()
  const detected = { ...prediction(), detections: [],
    summary: { total: 0, with_mask: 0, without_mask: 0, mask_weared_incorrect: 0 } }
  const saved = completedCameraPhoto(frame, detected)

  assert.equal(saved.frame, frame.frame)
  assert.equal(saved.result.request_id, detected.request_id)
  assert.deepEqual(saved.result.summary, detected.summary)
  assert.deepEqual(saved.result.detections, [])
  assert.equal(saved.original, null)
  assert.equal(saved.annotation, null)
})

test('记录与照片的 ID 不一致时拒绝保存，避免关联到其他拍照结果', async () => {
  await assert.rejects(saveCameraEntry({ record: { id: 'other-photo' }, photo: photo() }), /拍照记录与照片不匹配/)
})

test('浏览器禁用本地存储时所有记录操作明确报错', async t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB')
  Object.defineProperty(globalThis, 'indexedDB', { value: undefined, configurable: true })
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'indexedDB', previous)
    else delete globalThis.indexedDB
  })
  const frame = photo()
  const operations = [
    () => listCameraRecords(),
    () => readCameraPhoto(frame.id),
    () => saveCameraEntry({ record: { id: frame.id }, photo: frame }),
    () => deleteCameraRecord(frame.id),
    () => clearCameraRecords(),
  ]
  for (const operation of operations) await assert.rejects(operation(), /浏览器未提供本地存储/)
})

test('空间不足和其他存储错误提供可执行的提示', () => {
  assert.match(cameraStorageMessage(new DOMException('quota', 'QuotaExceededError')), /空间不足.*下载.*删除/)
  assert.equal(cameraStorageMessage(new Error('存储被禁用')), '存储被禁用')
  assert.match(cameraStorageMessage(null), /无法访问.*下载/)
})
