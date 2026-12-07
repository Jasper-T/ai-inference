# 模型前后处理

`model.architecture` 与必填的 `processing.pipeline` 共同选择配套的前后处理器。
`processing.preprocess` 和 `processing.postprocess` 分别提供参数覆盖，省略时使用各自默认值。
配置缺少 pipeline、使用旧 implementation 字段、平铺参数或未注册组合时，加载失败。

```yaml
model:
  architecture: yolo11
  name: yolo11n_coco
  path: ../models/yolo11n.onnx
processing:
  pipeline: cpu
  preprocess:
    source_color: BGR
    pad_value: 114
    scale_up: true
  postprocess:
    confidence_threshold: 0.35
    max_detections: 100
```

| architecture | pipeline | 前处理 | 后处理 |
| --- | --- | --- | --- |
| yolo11 | cpu | 居中 letterbox、RGB、除以 255、CHW，依据输入 dtype 转型 | 原始检测头解码、NMS、坐标还原 |
| rfdetr | cpu | 拉伸、RGB、ImageNet 归一化、CHW | 解码 dets 和 labels，映射原图坐标 |
| rfdetr | aipp | 拉伸、BGR、uint8 NHWC，颜色与归一化由静态 AIPP 完成 | 与 CPU 实现共用解码器 |
| rtdetr | cpu | Pillow 双线性缩放、RGB、除以 255、CHW，附原图宽高 | 读取 deploy 导出的 labels、boxes、scores |
| yunet | cpu | 拉伸、BGR、float32 CHW | 解码多尺度框和关键点，执行 NMS |
| sface | cpu | 五点对齐、RGB、float32 CHW | 提取特征并执行 L2 归一化 |

YOLO11 与 RT-DETR 从张量契约读取输入尺寸。动态空间维默认采用 640，可用 `processing.preprocess.input_size: [height, width]` 指定，显式值必须满足所有静态维度。

每次前处理返回 `InferInput`，包含具名批张量与逐图元数据。内置实现通过
`Geometry` 保存原图大小、实际缩放和补边。后处理从 `InferOutput.prepared` 读取同一请求的元数据。
`runtime` 控制模型推理引擎和批处理。切换 ORT provider 不会改变前后处理实现。

旧配置迁移时，在 `model` 中填写架构，删除顶层 `preprocess` 和 `postprocess`，
显式填写 `processing.pipeline`，将前处理参数写入 `processing.preprocess`，阈值、类别数等写入 `processing.postprocess`。旧的步骤列表会在加载配置时被拒绝。
自定义流程通过 Python 注册，见[扩展指南](extension.md)。


## 可配置参数

| 架构 / 流程 | preprocess 参数 | postprocess 参数 |
| --- | --- | --- |
| yolo11 / cpu | source_color、input_size、pad_value、scale_up | confidence_threshold、iou_threshold、max_detections、max_nms、agnostic_nms、clip_boxes、num_classes、layout、output_name |
| rfdetr / cpu | source_color、input_size、divisor、mean、std | threshold、num_classes、clip_boxes、integer_boxes、boxes_name、logits_name |
| rfdetr / aipp | source_color、input_size | 与 rfdetr / cpu 相同 |
| rtdetr / cpu | source_color、input_size | threshold、num_classes、clip_boxes、labels_name、boxes_name、scores_name |
| yunet / cpu | source_color、input_size | threshold、nms_threshold、top_k、max_detections、clip_boxes、num_classes |
| sface / cpu | source_color、aligned_input | output_name、dimensions |

每个参数由对应模型的参数类校验。input_size 的静态维必须与模型契约一致。
RF-DETR CPU 默认 divisor=255，mean=[0.485, 0.456, 0.406]，std=[0.229, 0.224, 0.225]，
计算公式为 (RGB / divisor - mean) / std，实际计算将 divisor 合并入均值和标准差。
AIPP 的颜色和归一化参数由转换时的模型产物决定。
