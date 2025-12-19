# check_install.py
import sys
import os

def check_installation():
    checks = []
    
    # 1. 检查Python版本
    py_version = sys.version_info
    if py_version >= (3, 8):
        checks.append(("✅", f"Python版本: {py_version.major}.{py_version.minor}"))
    else:
        checks.append(("❌", f"Python版本过低: {py_version.major}.{py_version.minor}"))
    
    # 2. 检查关键模块
    modules = ['flask', 'torch', 'torchvision', 'numpy', 'cv2', 'PIL', 'sklearn']
    for module in modules:
        try:
            __import__(module)
            checks.append(("✅", f"模块 {module} 已安装"))
        except:
            checks.append(("❌", f"模块 {module} 未安装"))
    
    # 3. 检查CUDA
    try:
        import torch
        if torch.cuda.is_available():
            checks.append(("✅", f"CUDA 可用 (GPU: {torch.cuda.get_device_name(0)})"))
        else:
            checks.append(("⚠️", "CUDA 不可用 (将使用CPU)"))
    except:
        checks.append(("❌", "torch未安装"))
    
    # 4. 检查目录结构
    dirs = [
        'patchcore',
        'inference_data/infer_model',
        'inference_data/uploaded_images',
        'inference_data/SAVE_heatmaps',
        'static'
    ]
    for d in dirs:
        if os.path.exists(d):
            checks.append(("✅", f"目录 {d} 存在"))
        else:
            checks.append(("❌", f"目录 {d} 不存在"))
    
    # 5. 检查核心文件
    files = [
        'server_integrated.py',
        'inference_api.py',
        'static/index.html',
        'patchcore/__init__.py',
        'patchcore/patchcore.py'
    ]
    for f in files:
        if os.path.exists(f):
            checks.append(("✅", f"文件 {f} 存在"))
        else:
            checks.append(("❌", f"文件 {f} 不存在"))
    
    # 打印结果
    print("="*60)
    print("环境检查结果")
    print("="*60)
    for status, msg in checks:
        print(f"{status} {msg}")
    print("="*60)
    
    # 统计
    success = sum(1 for s, _ in checks if s == "✅")
    total = len(checks)
    print(f"\n通过检查: {success}/{total}")
    
    if success == total:
        print("\n🎉 环境配置完美！可以启动服务了")
        return True
    else:
        print("\n⚠️ 存在问题，请根据上述提示修复")
        return False

if __name__ == '__main__':
    check_installation()