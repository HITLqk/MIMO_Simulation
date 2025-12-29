import numpy as np
from scipy.linalg import hadamard
import os


# ==========================================
# 1. 系统参数配置
# ==========================================
class RadarConfig:
    # 物理常数
    c = 3e8  # 光速 (m/s)

    # 波形参数
    fc = 35e9  # 载频 35 GHz
    lambda_val = c / fc  # 波长
    B = 150e6  # 带宽 150 MHz
    Tc = 5e-6  # Chirp 持续时间 5 us
    fs = 600e6  # 采样率 600 MHz

    # 调频斜率 Kr = B / Tc
    Kr = B / Tc  # 3e13 Hz/s

    # 结构参数
    Ns = int(Tc * fs)  # 每个Chirp的采样点数: 3000
    N_tx = 16  # 发射阵元数
    N_rx = 16  # 接收阵元数

    # 帧结构
    N_chirps = 16  # 每帧的Chirp数 (Hadamard编码长度)
    N_frames = 64  # 总帧数

    # 保存路径
    save_dir = './radar_data'


config = RadarConfig()

# 创建保存目录
if not os.path.exists(config.save_dir):
    os.makedirs(config.save_dir)

print(f"System Configured:")
print(f"  - Frequency: {config.fc / 1e9} GHz")
print(f"  - Bandwidth: {config.B / 1e6} MHz")
print(f"  - Sampling Rate: {config.fs / 1e6} MHz")
print(f"  - Samples per Chirp: {config.Ns}")
print(f"  - MIMO: {config.N_tx}Tx x {config.N_rx}Rx")
print(f"  - Frame Structure: {config.N_frames} Frames x {config.N_chirps} Chirps")

# ==========================================
# 2. 生成基带 Chirp 信号
# ==========================================
# 快时间向量 t within [0, Tc]
t_fast = np.linspace(0, config.Tc, config.Ns, endpoint=False)

# LFM 基带信号 s0(t) = exp(j * pi * Kr * t^2)
# 使用 complex64 节省内存
base_chirp = np.exp(1j * np.pi * config.Kr * t_fast ** 2).astype(np.complex64)

print(f"\nGenerated Base Chirp Signal. Shape: {base_chirp.shape}")

# ==========================================
# 3. 生成 MIMO 编码发射信号
# ==========================================
# 生成 16x16 Hadamard 矩阵
# H[m, l] 对应第 m 个发射阵元在第 l 个 chirp 的编码 (+1 或 -1)
H = hadamard(config.N_tx)

# 初始化发射信号数组
# 维度: [Tx通道(M), 帧数(K), Chirp数(L), 采样点(N)]
# 大小预估: 16 * 64 * 16 * 3000 * 8 bytes ≈ 393 MB
tx_signal = np.zeros((config.N_tx, config.N_frames, config.N_chirps, config.Ns), dtype=np.complex64)

print("Start generating Tx signals...")

# 填充数据
for m in range(config.N_tx):  # 遍历发射阵元
    for l in range(config.N_chirps):  # 遍历帧内 Chirp (编码维度)
        # 获取当前 (m, l) 的编码值
        code = H[m, l]

        # 加载编码后的 Chirp
        # 注意：这里直接是 code * base_chirp
        coded_chirp = code * base_chirp

        # 填充到所有帧 (所有帧的信号结构是重复的)
        # 利用 numpy 的广播机制一次性填充所有帧
        tx_signal[m, :, l, :] = coded_chirp

print(f"Tx Signal Generation Completed. Shape: {tx_signal.shape}")

# ==========================================
# 4. 保存数据
# ==========================================
# 保存发射信号
tx_file_path = os.path.join(config.save_dir, 'tx_signal.npy')
np.save(tx_file_path, tx_signal)

# 同时保存参数，供接收端读取使用
import pickle

params_path = os.path.join(config.save_dir, 'radar_params.pkl')
with open(params_path, 'wb') as f:
    pickle.dump(config, f)

print(f"\nData saved to:")
print(f"  - Signal: {tx_file_path}")
print(f"  - Params: {params_path}")
print(f"  - Size: {os.path.getsize(tx_file_path) / (1024 * 1024):.2f} MB")