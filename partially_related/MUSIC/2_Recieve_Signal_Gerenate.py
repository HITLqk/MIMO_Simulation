import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. 读取上一步的发射数据 ---
load_path = './radar_sim_data/step1_tx_data.npz'
if not os.path.exists(load_path):
    raise FileNotFoundError(f"未找到发射数据文件: {load_path}，请先运行 step1。")

data = np.load(load_path)
# 提取系统参数
fc = float(data['fc'])
Fs = float(data['Fs'])
Tp = float(data['Tp'])
M_tx = int(data['M'])
c = float(data['c'])
L = int(data['L'])
Y_tx = data['Y_tx']  # (64 x 24000)

# --- 2. 仿真参数配置 ---
# 接收阵元数 (文档中收发共用，均为64)
N_rx = 64
# 脉冲重复间隔
PRI = 60e-6
# 脉冲数 (CPI长度)
P_pulses = 64
# 噪声水平 (加性高斯白噪声)
SNR_dB = 10  # 假设信噪比，可调整

# 目标参数设置 (根据文档 source: 221 设定的场景)
# 格式: [角度(deg), 距离(m), 速度(m/s), RCS(幅度)]
# 注意：角度是相对于法线的夹角，正负号需根据坐标系定义
targets = [
    {'id': 1, 'theta': -30.0, 'range': 500.0, 'vel': 10.0, 'rcs': 1.0},
    {'id': 2, 'theta': 15.0, 'range': 1000.0, 'vel': 20.0, 'rcs': 1.0},
    {'id': 3, 'theta': 50.0, 'range': 700.0, 'vel': 30.0, 'rcs': 1.0}
]


# --- 3. 辅助函数 ---

def get_steering_vector(theta_deg, N):
    """生成导向矢量 (ULA)"""
    theta_rad = np.deg2rad(theta_deg)
    n = np.arange(N).reshape(-1, 1)
    # 假设半波长间距
    return np.exp(1j * np.pi * n * np.sin(theta_rad))


def add_noise(signal, snr_db):
    """添加复高斯白噪声"""
    sig_power = np.mean(np.abs(signal) ** 2)
    noise_power = sig_power / (10 ** (snr_db / 10))
    # 生成复数噪声 (实部虚部各占一半功率)
    noise = (np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape)) * np.sqrt(noise_power / 2)
    return signal + noise


# --- 4. 回波生成主循环 ---

print(f"开始生成回波数据 (脉冲数: {P_pulses}, 目标数: {len(targets)})...")

# 初始化接收数据张量: [接收阵元 x 快时间 x 慢时间]
# 维度: (64, 24000, 64) -> 约 750MB 内存 (complex128)
Raw_Echo = np.zeros((N_rx, L, P_pulses), dtype=complex)

# 预计算时间轴
t_fast = np.arange(L) / Fs  # 快时间轴 (0 ~ Tp)

for p in range(P_pulses):
    # 当前脉冲的累积时间 (用于慢时间多普勒)
    t_slow = p * PRI

    # 初始化当前脉冲的纯净回波 (叠加所有目标)
    # 维度: (N_rx, L)
    pulse_echo_sum = np.zeros((N_rx, L), dtype=complex)

    for tgt in targets:
        # --- A. 物理参数计算 ---
        theta = tgt['theta']
        R_tgt = tgt['range']
        v_tgt = tgt['vel']
        amp = tgt['rcs']

        # 考虑目标运动导致的距离微小变化 (可选，这里假设一个CPI内距离走动不跨距离门，但相位变化必须保留)
        # R_curr = R_tgt - v_tgt * t_slow
        # 为简化，物理延时取初始距离，相位包含运动项

        # 双程时延
        tau = 2 * R_tgt / c
        # 对应的采样点偏移
        delay_samples = int(np.round(tau * Fs))

        # 多普勒频率
        fd = 2 * v_tgt / (c / fc)  # f_d = 2v/lambda

        # --- B. 空间项 (MIMO核心公式) ---
        # 发射导向矢量 a_t (64x1)
        a_t = get_steering_vector(theta, M_tx)
        # 接收导向矢量 a_r (64x1)
        a_r = get_steering_vector(theta, N_rx)
        # 阵列响应矩阵 A_k = a_r * a_t.T (64x64)
        A_k = a_r @ a_t.T

        # --- C. 信号时延与多普勒 ---
        # 1. 对发射波形矩阵 Y_tx (64xL) 进行循环位移模拟时延
        # 注意：实际雷达是线性平移 (右侧截断，左侧补零)，这里用 roll 模拟
        # 物理上 Y_tx 的每一行对应一个发射阵元
        Y_shifted = np.zeros_like(Y_tx)
        if delay_samples < L:
            # 向右平移，左边补0
            Y_shifted[:, delay_samples:] = Y_tx[:, :-delay_samples]
        else:
            continue  # 目标超出最大采样窗

        # 2. 空间滤波 (关键步骤：发射波形被 A_k 混合)
        # (64x64) @ (64xL) -> (64xL)
        # 这一步模拟了：所有发射阵元的信号叠加到了目标上，反射后又被所有接收阵元接收
        Y_spatial = A_k @ Y_shifted

        # 3. 添加多普勒项
        # 快时间多普勒项 (intra-pulse)
        phase_fast = np.exp(1j * 2 * np.pi * fd * t_fast).reshape(1, -1)
        # 慢时间多普勒项 (inter-pulse)
        phase_slow = np.exp(1j * 2 * np.pi * fd * t_slow)
        # 综合相位 (包含反射系数)
        complex_scale = amp * np.exp(-1j * 2 * np.pi * fc * tau) * phase_slow

        # 叠加到总回波
        # Hadamard积: 加上快时间多普勒相位
        pulse_echo_sum += complex_scale * (Y_spatial * phase_fast)

    # --- D. 添加噪声并存储 ---
    # 对当前脉冲添加噪声
    pulse_noisy = add_noise(pulse_echo_sum, SNR_dB)
    Raw_Echo[:, :, p] = pulse_noisy

    if (p + 1) % 10 == 0:
        print(f"   已生成 {p + 1}/{P_pulses} 个脉冲...")

print("回波生成完成。")
print(f"数据维度: {Raw_Echo.shape} (Rx, FastTime, SlowTime)")

# --- 5. 数据保存 ---
save_dir = './radar_sim_data'
save_path = os.path.join(save_dir, 'step2_echo_data.npz')

np.savez(save_path,
         Raw_Echo=Raw_Echo,  # 核心接收数据
         targets=targets,  # 真值用于验证
         sys_params={  # 接收机参数
             'N_rx': N_rx,
             'PRI': PRI,
             'P_pulses': P_pulses,
             'SNR_dB': SNR_dB
         }
         )
print(f"回波数据已保存至: {save_path}")

# --- 6. 验证可视化 (查看第1个脉冲的时域波形) ---
plt.figure(figsize=(10, 6))
# 取第0个脉冲，第0个阵元的幅度
echo_amp = np.abs(Raw_Echo[0, :, 0])
plt.plot(t_fast * 1e6, echo_amp)
plt.xlabel('Time (us)')
plt.ylabel('Amplitude')
plt.title('Received Echo (Pulse 0, Rx Element 0)')
plt.grid(True)
# 标记目标理论位置
for tgt in targets:
    t_theory = 2 * tgt['range'] / c * 1e6
    plt.axvline(x=t_theory, color='r', linestyle='--', alpha=0.5, label=f"Target {tgt['range']}m")
plt.legend()
plt.show()