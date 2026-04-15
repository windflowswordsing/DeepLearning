import os

# 你的路径
path = r"D:\DeepLearn\data\MNIST\raw"
print("检查路径：", path)

# 看看里面有什么
if os.path.exists(path):
    files = os.listdir(path)
    print("文件夹里的文件：")
    for f in files:
        print("  -", f)
else:
    print("❌ 路径不存在！")