import numpy as np
import os
import pickle
import time


# ==========================================
# 必须包含配置类定义 (为了pickle加载)
# ==========================================
class RadarConfig:
    c = 3e8
    fc = 35e9
    lambda_val = c / fc
    B = 150e6
    Tc = 5e-6
    fs = 600e6
    Kr = B / Tc
    Ns = int(Tc * fs)
    N_tx = 16
    N_rx = 16
    N_chirps = 16
    N_frames = 64
    save_dir = './radar_data'


# ==========================================
# 1. 准备工作
# ==========================================
load_dir = './radar_data'
tx_path = os.path.join(load_dir, 'tx_signal.npy')
params_path = os.path.join(load_dir, 'radar_params.pkl')

print("Loading Tx signals and configuration...")
tx_signal = np.load(tx_path)  # Shape: [16, 64, 16, 3000]
with open(params_path, 'rb') as f:
    config = pickle.load(f)

# 目标参数
target_R = 1000.0  # 距离 (m)
target_V = 20.0  # 速度 (m/s)
target_Angle = 30.0  # 角度 (度)
target_RCS = 1.0  # RCS (m^2)

# 转换为弧度
theta_rad = np.deg2rad(target_Angle)

# 计算多普勒频率 fD = 2V/lambda
fd = 2 * target_V / config.lambda_val
print(f"Target Parameters:")
print(f"  - Range: {target_R} m")
print(f"  - Velocity: {target_V} m/s (Doppler: {fd / 1000:.2f} kHz)")
print(f"  - Angle: {target_Angle} deg")

# ==========================================
# 2. 几何与时延计算
# ==========================================
# 阵列配置：ULA, 间距 d = lambda/2
d = config.lambda_val / 2

# 发射阵元位置 (假设中心为0)
tx_pos = (np.arange(config.N_tx) - (config.N_tx - 1) / 2) * d
# 接收阵元位置 (假设与发射阵列共址)
rx_pos = (np.arange(config.N_rx) - (config.N_rx - 1) / 2) * d

# 计算每个 Tx-Rx 对的波程差
# tau_mn = 2R/c - (xm + xn) * sin(theta) / c
# 这是一个 [16, 16] 的矩阵
tau_matrix = np.zeros((config.N_tx, config.N_rx))

for m in range(config.N_tx):
    for n in range(config.N_rx):
        spatial_delay = (tx_pos[m] + rx_pos[n]) * np.sin(theta_rad) / config.c
        tau_matrix[m, n] = 2 * target_R / config.c - spatial_delay

print(f"Delay Matrix Calculated. Mean Delay: {np.mean(tau_matrix) * 1e6:.2f} us")
if np.mean(tau_matrix) > config.Tc:
    print(
        "NOTE: Delay is larger than Chirp duration. Echo will spill into subsequent chirps (Range Ambiguity simulation).")

# ==========================================
# 3. 信号生成 (向量化处理)
# ==========================================
print("Starting Echo Generation...")
start_time = time.time()

# 为了模拟连续时间延迟，我们将 Tx 信号展平为 [N_tx, Total_Samples]
# Total Samples = 64 Frames * 16 Chirps * 3000 Samples = 3,072,000
tx_flattened = tx_signal.reshape(config.N_tx, -1)
total_samples = tx_flattened.shape[1]

# 生成接收信号容器 [N_rx, Total_Samples]
# 使用 complex64 节省内存
rx_flattened = np.zeros((config.N_rx, total_samples), dtype=np.complex64)

# 生成全时间轴用于多普勒计算
# t_global: 0 ~ Total_Time
t_global = np.arange(total_samples) / config.fs
# 多普勒相位项 exp(j * 2 * pi * fd * t)
# 注意：多普勒是对“回波”施加的，严格来说应该是 t - tau，但对于窄带多普勒近似，用 t 即可
doppler_phasor = np.exp(1j * 2 * np.pi * fd * t_global).astype(np.complex64)

# 信号幅度 A
# 假设经过放大后的幅度归一化为 1.0 (根据 prompt 的噪声比定义)
signal_amp = 1.0

# 核心循环：遍历所有 Tx-Rx 对
# 利用 Python 的循环外层，内部用 NumPy 数组操作
for m in range(config.N_tx):
    # 提取当前 Tx 的连续流
    tx_stream = tx_flattened[m, :]

    for n in range(config.N_rx):
        # 1. 获取该通道的时延
        tau = tau_matrix[m, n]

        # 2. 将时延转换为样本数
        delay_samples = int(np.round(tau * config.fs))

        # 3. 施加时延 (线性移位)
        # 模拟物理传播：信号向右移动 (t -> t - tau)
        # 超出范围的部分补0 (还没发出来的信号或者是结束后的)
        if delay_samples < total_samples:
            # Shift right
            tx_delayed = np.zeros_like(tx_stream)
            tx_delayed[delay_samples:] = tx_stream[:-delay_samples]
        else:
            tx_delayed = np.zeros_like(tx_stream)  # 延迟太大了，完全收不到

        # 4. 施加相位项
        # Carrier Phase: exp(-j * 2 * pi * fc * tau)
        # 注意：这里不仅包含阵列几何相位，也包含距离带来的相位旋转
        phase_shift = np.exp(-1j * 2 * np.pi * config.fc * tau)

        # 5. 叠加信号
        # Rx = A * Tx(t-tau) * CarrierPhase * DopplerPhase
        rx_component = signal_amp * tx_delayed * phase_shift * doppler_phasor

        # 累加到接收通道 n
        rx_flattened[n, :] += rx_component

print(f"Signal superposition done in {time.time() - start_time:.2f} seconds.")

# ==========================================
# 4. 添加噪声
# ==========================================
# 噪声方差 = 信号幅度平方 * 1e-3
# 此时信号幅度约为 16 (因为是16个Tx叠加，如果相干的话)。
# 假设 prompt 指的是“单个收发对回波表达式中的信噪比”，即相对于 signal_amp=1.0
# Noise Power = 1.0^2 * 1e-3
noise_power = (signal_amp ** 2) * 1e-3
noise_std = np.sqrt(noise_power / 2)  # 除以2是因为复高斯噪声 (实部虚部各分一半功率)

print(f"Adding Noise (Power={noise_power})...")
noise = noise_std * (np.random.randn(config.N_rx, total_samples) +
                     1j * np.random.randn(config.N_rx, total_samples))

rx_raw = rx_flattened + noise

# ==========================================
# 5. 重塑与保存
# ==========================================
# 重塑回 [Rx, Frame, Chirp, Sample]
rx_signal_structured = rx_raw.reshape(config.N_rx, config.N_frames, config.N_chirps, config.Ns)

save_path = os.path.join(config.save_dir, 'rx_signal.npy')
np.save(save_path, rx_signal_structured)

print(f"Rx Signal Saved to: {save_path}")
print(f"Final Shape: {rx_signal_structured.shape}")
print(f"Size: {os.path.getsize(save_path) / (1024 * 1024):.2f} MB")