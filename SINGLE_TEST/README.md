如何在电脑上配置single_test单图检测模块

SINGLE_TEST文件架构如下：

```
D:\CODING_SAVES\INSPECTION\SINGLE_TEST
├─capsule_to_test #【非功能区】一个预留地，存放你要用来检测的test图。
│  ├─crack
│  ├─faulty_imprint
│  ├─good
│  ├─poke
│  ├─scratch
│  └─squeeze
├─inference_data # 模型地址+结果返回+上传图片
│  ├─infer_model # 这里存放了infer model推理模型（其下有faiss文件）
│  │  └─capsule
│  ├─save_heatmaps
│  │  ├─contours
│  │  ├─heatmap
│  │  ├─original
│  │  └─overlay
│  └─uploaded_images
├─inference_data_save #【非功能区】仅存档用。后续参考这里调整inference_data的架构
│  ├─infer_model
│  │  ├─capsule
│  │  │  ├─IM224_WR50_L2-3_P01_D1024-1024_PS-3_AN-1_S0
│  │  │  │  └─models
│  │  │  │      ├─mvtec_bottle
│  │  │  │      ├─mvtec_cable
│  │  │  │      ├─mvtec_capsule
│  │  │  │      ├─mvtec_carpet
│  │  │  │      ├─mvtec_grid
│  │  │  │      ├─mvtec_hazelnut
│  │  │  │      ├─mvtec_leather
│  │  │  │      ├─mvtec_metal_nut
│  │  │  │      ├─mvtec_pill
│  │  │  │      ├─mvtec_screw
│  │  │  │      ├─mvtec_tile
│  │  │  │      ├─mvtec_toothbrush
│  │  │  │      ├─mvtec_transistor
│  │  │  │      ├─mvtec_wood
│  │  │  │      └─mvtec_zipper
│  │  │  └─IM320_WR50_L2-3_P001_D1024-1024_PS-5_AN-3_S39
│  │  │      └─models
│  │  │          ├─mvtec_bottle
│  │  │          ├─mvtec_cable
│  │  │          ├─mvtec_capsule
│  │  │          ├─mvtec_carpet
│  │  │          ├─mvtec_grid
│  │  │          ├─mvtec_hazelnut
│  │  │          ├─mvtec_leather
│  │  │          ├─mvtec_metal_nut
│  │  │          ├─mvtec_pill
│  │  │          ├─mvtec_screw
│  │  │          ├─mvtec_tile
│  │  │          ├─mvtec_toothbrush
│  │  │          ├─mvtec_transistor
│  │  │          ├─mvtec_wood
│  │  │          └─mvtec_zipper
│  │  ├─IM224_WR50_L2-3_P01_D1024-1024_PS-3_AN-1_S0
│  │  │  └─models
│  │  │      ├─mvtec_bottle
│  │  │      ├─mvtec_cable
│  │  │      ├─mvtec_capsule
│  │  │      ├─mvtec_carpet
│  │  │      ├─mvtec_grid
│  │  │      ├─mvtec_hazelnut
│  │  │      ├─mvtec_leather
│  │  │      ├─mvtec_metal_nut
│  │  │      ├─mvtec_pill
│  │  │      ├─mvtec_screw
│  │  │      ├─mvtec_tile
│  │  │      ├─mvtec_toothbrush
│  │  │      ├─mvtec_transistor
│  │  │      ├─mvtec_wood
│  │  │      └─mvtec_zipper
│  │  ├─IM320_WR50_L2-3_P001_D1024-1024_PS-5_AN-3_S39
│  │  │  └─models
│  │  │      ├─mvtec_bottle
│  │  │      ├─mvtec_cable
│  │  │      ├─mvtec_capsule
│  │  │      ├─mvtec_carpet
│  │  │      ├─mvtec_grid
│  │  │      ├─mvtec_hazelnut
│  │  │      ├─mvtec_leather
│  │  │      ├─mvtec_metal_nut
│  │  │      ├─mvtec_pill
│  │  │      ├─mvtec_screw
│  │  │      ├─mvtec_tile
│  │  │      ├─mvtec_toothbrush
│  │  │      ├─mvtec_transistor
│  │  │      ├─mvtec_wood
│  │  │      └─mvtec_zipper
│  │  └─save_model_name
│  ├─save_heatmaps
│  │  ├─contours
│  │  ├─heatmap
│  │  ├─original
│  │  └─overlay
│  └─uploaded_images
├─patchcore # 核心环境包
│  ├─datasets
│  ├─networks
│  └─__pycache__ #用来在你改变py文件名的时候自动更新全部引用
├─src #【非功能区】一个存档；当你修改了上面patchcore但是出错并且想回到原版时候来这里找
│  └─patchcore
│      ├─datasets
│      ├─networks
│      └─__pycache__
├─static #用于存放前端
└─__pycache__

server_integrated.py # 后端代码文件，run这个，然后在终端找到网页地址（本地）
inference_api.py  # 核心推理脚本，调用patchcore包，并指定推理模式（平均集成）
starter.py # 非功能区，用来在当前目录下检测包环境等简单调试操作
requirements.txt #用来一键安装包和环境
```





