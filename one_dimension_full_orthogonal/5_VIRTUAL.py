import numpy as np
import matplotlib.pyplot as plt
import os
import pickle


# ==========================================
# 配置类定义
# ==========================================
class RadarConfig:
    c = 3e8
    fc = 35e9
    lambda_val = c / fc
    B = 150e6
    Tc = 5e-6
    fs = 600e6
    T_frame = 16 * Tc
    N_tx = 16
    N_rx = 16
    N_chirps = 16
    N_frames = 64
    save_dir = './radar_data'


# ==========================================
# 1. 加载数据
# ==========================================
load_dir = './radar_data'
# 加载上一路 Doppler FFT 提取出的峰值处的数据
# Shape: [Tx=16, Rx=16] (复数数据)
doppler_data_path = os.path.join(load_dir, 'doppler_peak_data.npy')
params_path = os.path.join(load_dir, 'radar_params.pkl')

print("Loading Doppler peak data...")
if not os.path.exists(doppler_data_path):
    raise FileNotFoundError("Doppler peak data not found. Please run the Doppler FFT step first.")

spatial_matrix = np.load(doppler_data_path)
with open(params_path, 'rb') as f:
    config = pickle.load(f)

print(f"Data loaded. Shape: {spatial_matrix.shape} (Tx, Rx)")

# ==========================================
# 2. 虚拟阵列合成 (Virtual Array Synthesis)
# ==========================================
print("\n--- Step: Virtual Array Construction ---")

# 2.1 初始化虚拟阵列
# 虚拟阵元数 = N_tx + N_rx - 1 = 16 + 16 - 1 = 31
N_virtual = config.N_tx + config.N_rx - 1
virtual_array = np.zeros(N_virtual, dtype=np.complex64)

# 用于记录每个虚拟阵元叠加了多少次（用于观察或归一化，虽题目要求直接相加）
redundancy_count = np.zeros(N_virtual, dtype=int)

# 2.2 遍历叠加
# 虚拟索引 u = m (Tx) + n (Rx)
print("Synthesizing virtual aperture...")
for m in range(config.N_tx):
    for n in range(config.N_rx):
        u = m + n

        # 核心操作：直接累加
        # 这里蕴含了相位对齐的假设。如果硬件存在误差，这里需要乘以校准相位
        virtual_array[u] += spatial_matrix[m, n]

        redundancy_count[u] += 1

print(f"Virtual Array synthesized. Length: {len(virtual_array)}")

# ==========================================
# 3. 结果可视化
# ==========================================
plt.figure(figsize=(12, 5))

# 子图1: 幅度分布 (展示三角形加权效应)
plt.subplot(1, 2, 1)
plt.bar(np.arange(N_virtual), np.abs(virtual_array), color='teal', alpha=0.7, label='Signal Amplitude')
# 叠加显示理论的叠加次数（缩放以便对比）
scale_factor = np.max(np.abs(virtual_array)) / np.max(redundancy_count)
plt.plot(redundancy_count * scale_factor, 'r--', label='Theoretical Redundancy (Triangle)')
plt.title("Virtual Array Amplitude Distribution")
plt.xlabel("Virtual Element Index (u)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True, alpha=0.3)

# 子图2: 相位分布 (展示由于角度引起的线性相位变化)
plt.subplot(1, 2, 2)
plt.plot(np.angle(virtual_array), 'o-', color='purple')
plt.title("Virtual Array Phase Distribution")
plt.xlabel("Virtual Element Index (u)")
plt.ylabel("Phase (rad)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ==========================================
# 4. 保存数据 (为 MUSIC 准备)
# ==========================================
save_path_virtual = os.path.join(config.save_dir, 'virtual_array_signal.npy')
np.save(save_path_virtual, virtual_array)

print(f"\nVirtual array data saved to: {save_path_virtual}")
print(f"Ready for MUSIC processing.")