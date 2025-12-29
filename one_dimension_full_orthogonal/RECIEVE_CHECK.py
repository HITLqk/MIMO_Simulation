import numpy as np
import matplotlib.pyplot as plt
import os
import pickle

# ==========================================
# 重新定义配置类 (Pickle加载必须)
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
# 0. 加载数据
# ==========================================
load_dir = './radar_data'
tx_path = os.path.join(load_dir, 'tx_signal.npy')
rx_path = os.path.join(load_dir, 'rx_signal.npy')
params_path = os.path.join(load_dir, 'radar_params.pkl')

print("Loading data...")
tx_signal = np.load(tx_path)
rx_signal = np.load(rx_path)
with open(params_path, 'rb') as f:
    config = pickle.load(f)

print(f"Tx Shape: {tx_signal.shape}")
print(f"Rx Shape: {rx_signal.shape}")

# ==========================================
# 1. 理论时延计算
# ==========================================
target_R = 1000.0
tau_ideal = 2 * target_R / config.c
delay_samples_ideal = int(round(tau_ideal * config.fs))

print("\n--- Theoretical Delay ---")
print(f"Target Range: {target_R} m")
print(f"Time Delay:   {tau_ideal*1e6:.2f} us")
print(f"Sample Delay: {delay_samples_ideal} samples")
print(f"Chirp Length: {config.Ns} samples")
print(f"Expected Behavior: Signal should shift by {delay_samples_ideal} samples.")
print(f"                   (Ideally appearing in Chirp #{delay_samples_ideal // config.Ns} at offset {delay_samples_ideal % config.Ns})")

# ==========================================
# 2. 时域波形直观检查 (关键！)
# ==========================================
# 我们选取第0帧，将前3个Chirp展平，观察信号何时出现
# Tx[0] vs Rx[0]
n_chirps_to_view = 3
tx_flatten = tx_signal[0, 0, :n_chirps_to_view, :].reshape(-1)
rx_flatten = rx_signal[0, 0, :n_chirps_to_view, :].reshape(-1)

time_axis = np.arange(len(rx_flatten)) / config.fs * 1e6 # us

plt.figure(figsize=(14, 6))

# 绘制发射幅度
plt.subplot(2, 1, 1)
plt.plot(time_axis, np.abs(tx_flatten), color='blue', label='Tx Amplitude')
plt.title("Tx Signal (First 3 Chirps)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.legend()

# 绘制接收幅度
plt.subplot(2, 1, 2)
plt.plot(time_axis, np.abs(rx_flatten), color='red', label='Rx Amplitude (Echo + Noise)')
# 标记理论开始位置
plt.axvline(x=tau_ideal*1e6, color='green', linestyle='--', linewidth=2, label=f'Expected Return ({tau_ideal*1e6:.2f} us)')
plt.title("Rx Signal (Check for Delay)")
plt.xlabel("Time (us)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

# ==========================================
# 3. 互相关验证 (精确计算时延)
# ==========================================
print("\n--- Cross-Correlation Check ---")
# 计算 Tx 和 Rx 的互相关，寻找峰值位置
# 为了速度，只取前 6000 个点计算
corr = np.correlate(rx_flatten[:8000], tx_flatten[:8000], mode='full')
lags = np.arange(len(corr)) - (len(tx_flatten[:8000]) - 1)

# 找到峰值 lag
peak_idx = np.argmax(np.abs(corr))
measured_lag = lags[peak_idx]

print(f"Measured Lag (Samples): {measured_lag}")
print(f"Error: {measured_lag - delay_samples_ideal} samples")

if abs(measured_lag - delay_samples_ideal) < 5:
    print(">> Delay Check PASSED (Matches Physics).")
else:
    print(">> Delay Check FAILED (Check simulation logic).")

# ==========================================
# 4. 幅度与噪声底检查
# ==========================================
print("\n--- SNR & Noise Floor Check ---")
# 1. 信号区：取理论有回波的地方
signal_region = rx_flatten[delay_samples_ideal : delay_samples_ideal+200]
signal_power = np.mean(np.abs(signal_region)**2)

# 2. 噪声区：取最开始的一段（回波还没回来的时间段）
# 注意：前4000个点理论上应该只有噪声
noise_region = rx_flatten[0 : 3000]
noise_power = np.mean(np.abs(noise_region)**2)

# 3. 理论噪声功率
# 代码中设定噪声方差 = 1.0^2 * 1e-3
expected_noise_power = 1e-3

print(f"Measured Signal Power (Approx): {signal_power:.4f}")
print(f"Measured Noise Power (Silence Zone): {noise_power:.6f}")
print(f"Expected Noise Power: {expected_noise_power:.6f}")

# 检查
if 0.5 * expected_noise_power < noise_power < 2.0 * expected_noise_power:
    print(">> Noise Level Check PASSED.")
else:
    print(">> Noise Level Check WARNING (Might be due to random variance or overlapping).")

if signal_power > 10 * noise_power:
    print(">> Signal Presence Check PASSED (Clear Echo Detected).")
else:
    print(">> Signal Presence Check FAILED (Signal too weak).")