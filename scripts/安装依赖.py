"""
安装脚本 - 包含所有必要的依赖
"""
import subprocess
import sys
import os

def run_command(cmd, description):
    """运行命令并显示进度"""
    print(f"\n正在 {description}...")
    print(f"命令: {' '.join(cmd[:3])}...")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False, text=True)
        print(f"✓ {description}完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description}失败")
        print(f"错误: {e}")
        return False
    except KeyboardInterrupt:
        print("\n\n安装被用户中断")
        return False

def main():
    print("=" * 60)
    print("LSTM 古诗生成 - 依赖安装脚本")
    print("=" * 60)
    
    # 检查Python版本
    print(f"\nPython版本: {sys.version}")
    
    # 设置pip镜像源
    mirror_sources = [
        "https://pypi.tuna.tsinghua.edu.cn/simple",
        "https://mirrors.aliyun.com/pypi/simple",
        "https://pypi.douban.com/simple",
    ]
    
    current_source = None
    for source in mirror_sources:
        print(f"\n尝试使用镜像源: {source}")
        test_cmd = [sys.executable, "-m", "pip", "install", "--dry-run", "torch", "-i", source]
        try:
            result = subprocess.run(test_cmd, capture_output=True, timeout=10)
            if result.returncode == 0:
                current_source = source
                print(f"✓ 镜像源 {source} 可用")
                break
            else:
                print(f"✗ 镜像源 {source} 不可用")
        except:
            print(f"✗ 镜像源 {source} 连接失败")
    
    if not current_source:
        print("\n⚠️ 所有镜像源都不可用，将使用默认源")
        current_source = "https://pypi.org/simple"
    
    # 需要安装的包
    packages = [
        ("PyTorch (CPU版本)", ["pip", "install", "torch", "torchaudio", "-i", current_source]),
        ("Gensim (词向量)", ["pip", "install", "gensim", "-i", current_source]),
        ("Matplotlib (绘图)", ["pip", "install", "matplotlib", "-i", current_source]),
    ]
    
    print("\n" + "=" * 60)
    print("开始安装依赖包")
    print("=" * 60)
    
    for desc, cmd in packages:
        if not run_command(cmd, desc):
            print(f"\n⚠️ {desc} 安装失败，请手动运行:")
            print(f"  {' '.join(cmd)}")
    
    # 验证安装
    print("\n" + "=" * 60)
    print("验证安装")
    print("=" * 60)
    
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
        print(f"  CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("✗ PyTorch 未成功安装")
    
    try:
        import gensim
        print(f"✓ Gensim: {gensim.__version__}")
    except ImportError:
        print("✗ Gensim 未成功安装")
    
    try:
        import matplotlib
        print(f"✓ Matplotlib: {matplotlib.__version__}")
    except ImportError:
        print("✗ Matplotlib 未成功安装")
    
    print("\n" + "=" * 60)
    print("安装完成！")
    print("=" * 60)
    print("\n下一步: 运行 python torch_七言古诗生成.py 开始训练")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n发生错误: {e}")
        import traceback
        traceback.print_exc()
