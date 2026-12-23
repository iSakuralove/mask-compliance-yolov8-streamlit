---
name: MASK 口罩合规检测控制台
description: YOLOv8s 三分类检测与历史评估
colors:
  workspace: "#f6f8fa"
  panel: "#ffffff"
  navigation: "#0e192c"
  navigation-surface: "#14243d"
  text: "#171f2b"
  muted-text: "#616e7d"
  border: "#dee3eb"
  primary: "#1c6bdb"
  primary-soft: "#e8f2ff"
  with-mask: "#1aa36e"
  without-mask: "#e53045"
  incorrect-wear: "#f09114"
  with-mask-caption: "#08784e"
  without-mask-caption: "#bf1830"
  incorrect-wear-caption: "#995508"
typography:
  page-title:
    fontFamily: "Inter Variable, Noto Sans SC Variable, sans-serif"
    fontSize: "22px"
    fontWeight: 700
    lineHeight: "30px"
  section-title:
    fontFamily: "Inter Variable, Noto Sans SC Variable, sans-serif"
    fontSize: "18px"
    fontWeight: 650
    lineHeight: 1.5
  body:
    fontFamily: "Inter Variable, Noto Sans SC Variable, sans-serif"
    fontSize: "14px"
  label:
    fontFamily: "Inter Variable, Noto Sans SC Variable, sans-serif"
    fontSize: "12px"
rounded:
  panel: "13px"
  detection-stage: "14px"
  metric: "10px"
  pill: "30px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  panel-inset: "20px"
  panel-inset-wide: "24px"
  column-gap: "28px"
  desktop-gutter: "48px"
components:
  primary-button:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.panel}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    height: "30px"
    padding: "0 16px"
  panel:
    backgroundColor: "{colors.panel}"
    rounded: "{rounded.panel}"
  metric-tile:
    backgroundColor: "{colors.workspace}"
    rounded: "{rounded.metric}"
---

# MASK 控制台设计规范

## Overview

控制台面向桌面演示。图片检测用大图展示待检画面和检测框，右侧集中呈现三类统计、推理参数与下载操作。模型评估上半区展示历史比较表、分类柱条和关键指标，训练曲线与来源可向下查看。 [Figma 图片检测](https://www.figma.com/design/tFLn3IMpPWupA3zj3zYYCf?node-id=6-2) · [Figma 模型评估](https://www.figma.com/design/tFLn3IMpPWupA3zj3zYYCf?node-id=6-290)

## Colors

深蓝用于导航和检测舞台，浅灰底突出白色内容面板，蓝色标识主操作、当前导航与焦点。绿色、红色、橙色依次用于已佩戴、未佩戴和佩戴不规范。检测标签采用更深的分类底色搭配白字。分类名称和数字与颜色同时保留。 [CSS 变量](frontend/src/styles.css)

## Typography

Inter Variable 与 Noto Sans SC Variable 随应用打包，分别覆盖拉丁字符、数字和中文。宽屏页标题 22 px，面板标题 18 px，通用正文 14 px，操作标签 12 px。检测数值使用等宽数字。 [字体加载](frontend/src/main.tsx)

## Layout

- 1920 × 1080 下，展开侧栏宽 264 px，页眉高 92 px，内容两侧留 48 px。侧栏折叠宽 80 px，切换用 240 ms，系统启用减少动态效果时立即切换。
- 图片页来源栏在上，左侧 952 × 744 px 检测面板与右侧约 580 px 的摘要并排，下面放六张示例和检测明细。
- 评估页先显示介绍和四行历史比较表，下方三类指标柱与关键指标两栏并排。评估图、训练曲线和来源在其后。
- 1600 px 及以下缩小外边距，1200 px 及以下检测主区改为单列，760 px 及以下侧栏改为图标栏、评估指标改为单列。长表在面板内横向滚动。 [布局规则](frontend/src/styles.css)

## Elevation & Depth

常用面板以浅色边框界定。导航、检测画面、指标底色和错误提示通过不同底色建立层级。加载状态覆盖当前画面。

## Components

- 主按钮、选项卡和阈值滑块沿用 shadcn/ui 组件，图标来自 Lucide，训练曲线由 Recharts 渲染。侧栏折叠后仍保留每个导航链接的无障碍名称。 [组件来源](reports/phase2/design/component-sources.json)
- 检测框依据原图坐标随画面缩放。图片和拍照预览将标签放在框线之上，并测量邻近标签以调整位置。下载沿用后端生成的原尺寸 PNG。 [标注组件](frontend/src/components/DetectionImage.tsx)
- 设备、运行状态、推理耗时和分类数值接真实响应。历史评估注明指标口径与样本量，缺失数据使用“未记录”或“未评估”。 [历史来源](backend/data/sources.json)
- 页眉模型选择器使用原生 `select` 保持全局可见，选项显示短名称和原始类别数。摘要中的模型卡显示实际格式、设备、原始类别名以及统一到三种合规语义的映射，避免把二分类或七分类权重伪装成三分类模型。
- 六张示例图来自现有 `test_images/`，评估栅格及矢量素材来自现有 `assets/metrics/`。Figma 截图用于复核；运行中的结果图由当前请求生成。 [素材与截图索引](reports/phase2/README.md)
