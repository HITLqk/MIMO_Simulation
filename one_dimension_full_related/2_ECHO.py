import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. 系统参数配置
# ==========================================
# 路径配置
input_dir = './radar_data'
output_dir = './radar_data_echo'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 加载字典与波形
phase_dict = np.load(os.path.join(input_dir, 'phase_dictionary_complex.npy'))
theta_scan = np.load(os.path.join(input_dir, 'scan_angles.npy'))
# 注意：之前的LFM只有10us，现在要求40us，我们需要重新生成发射波形
# 物理参数
c = 3e8
fc = 35e9
lambda_ = c / fc
B = 150e6
fs = 600e6
Tp = 40e-6  # 更新为 40us
N_samples = int(Tp * fs)

# 目标参数
R_start = 1000.0  # 初始距离
v_target = 20.0  # 径向速度 (m/s), 远离为正，接近为负。假设远离。
theta_target_deg = 30.0
theta_target = np.deg2rad(theta_target_deg)
RCS = 1.0  # 1 m^2

# 扫描结构参数
N_frames = 64  # 总帧数
N_beams = 64  # 单帧波位数
N_dwell = 16  # 单波位驻留脉冲数
PRI = Tp  # 脉冲重复间隔 (这里假设占空比100%连续波雷达逻辑，或紧凑脉冲)

# 计算时间步进
# 每一个脉冲的时间 = Tp
# 每一个波位的时间 = 16 * Tp
# 每一帧的时间 = 64 * 16 * Tp
total_pulses_per_frame = N_beams * N_dwell

print(f"--- 仿真参数确认 ---")
print(f"快时间点数: {N_samples}")
print(f"单帧时长: {total_pulses_per_frame * Tp * 1000:.2f} ms")
print(f"总时长: {N_frames * total_pulses_per_frame * Tp:.2f} s")
print(f"目标总移动量: {v_target * N_frames * total_pulses_per_frame * Tp:.2f} m")

# ==========================================
# 2. 核心信号生成函数
# ==========================================
# 重新生成 40us 的 LFM 发射波形
t_fast = np.arange(0, Tp, 1 / fs)
mu = B / Tp
s_tx = np.exp(1j * np.pi * mu * (t_fast - Tp / 2) ** 2)  # 基带发射波形


def calculate_array_gain(beam_angle, target_angle, N=64, d_lam=0.5):
    """
    计算相控阵的合成增益 (Tx + Rx 双程)
    这里模拟了: 发射波束指向 beam_angle -> 照射目标 -> 接收波束指向 beam_angle -> 合成
    物理本质是 Sinc 函数的乘积
    """
    # 空间相位差 delta_phi
    u = np.sin(beam_angle) - np.sin(target_angle)
    # 阵列因子 Array Factor (归一化)
    # AF = sin(N * pi * d_lam * u) / sin(pi * d_lam * u)
    numerator = np.sin(N * np.pi * d_lam * u)
    denominator = N * np.sin(np.pi * d_lam * u)

    # 避免分母为0
    if abs(denominator) < 1e-9:
        af = 1.0
    else:
        af = numerator / denominator

    # 双程增益 (Tx * Rx)
    return af * af


# ==========================================
# 3. 逐帧生成与保存主循环
# ==========================================
global_time = 0.0  # 全局时间追踪

# 为了演示，我们把第0帧的数据留着画图
demo_signal_hit = None
demo_signal_miss = None

for frame_idx in range(N_frames):
    # 初始化单帧容器: [波位, 驻留脉冲, 快时间]
    # 使用 float32 (complex64) 节省一半内存
    frame_data = np.zeros((N_beams, N_dwell, N_samples), dtype=np.complex64)

    print(f"正在处理第 {frame_idx + 1}/{N_frames} 帧...", end='\r')

    for beam_idx in range(N_beams):
        current_beam_angle = theta_scan[beam_idx]

        # 1. 计算当前波位指向目标的“命中率” (阵列增益)
        # 如果波束没扫到目标，gain 接近 0，回波就是纯噪声
        array_gain = calculate_array_gain(current_beam_angle, theta_target)

        # 2. 驻留期内的脉冲生成
        for pulse_idx in range(N_dwell):
            # 更新当前脉冲的绝对时间
            # 时间 = 之前的帧 + 之前的波位 + 当前脉冲
            current_pulse_global_idx = (frame_idx * total_pulses_per_frame) + \
                                       (beam_idx * N_dwell) + pulse_idx

            # 目标当前位置 (考虑运动)
            # R(t) = R0 - v * t (注意 v 方向: +20m/s 表示远离)
            # 修正: 题目说 "沿着径向的20m/s"。通常雷达里远离导致延迟增加。
            r_current = R_start + v_target * global_time

            # 双程延时
            tau = 2 * r_current / c

            # 生成回波 (Echo Generation)
            # -------------------------------------------------
            # A. 延时 (时域卷积或频域相移，LFM可用循环移位近似)
            # 计算延迟对应的采样点数
            delay_samples = int(tau * fs)

            # B. 多普勒相位项 (Slow Time Phase Shift)
            # phi_doppler = -4 * pi * R(t) / lambda
            # 这个项包含了多普勒频移
            phase_doppler = np.exp(-1j * 4 * np.pi * r_current / lambda_)

            # C. 构建信号
            # 信号幅度 = 发射幅度 * 双程路径损耗(简化) * 阵列增益 * RCS
            # 简化雷达方程，假设 1000m 处基础SNR (阵列合成前) 较低，合成后较高
            # 这里的 array_gain 已经是 (Tx+Rx) 的综合效果，相当于 64路移相叠加后的结果
            amp = 1.0 * array_gain * RCS

            # 生成基带回波：移位 + 相位
            # 注意：如果 delay_samples > N_samples，说明目标太远超出了接收窗
            # 在 1000m 处，delay 约为 6.6us，远小于 40us，所以在窗内

            if delay_samples < N_samples:
                # 创建全零
                echo_pulse = np.zeros(N_samples, dtype=complex)
                # 填充有效信号 (简单的时域移位，忽略截断效应)
                valid_len = N_samples - delay_samples
                echo_pulse[delay_samples:] = s_tx[:valid_len] * amp * phase_doppler
            else:
                echo_pulse = np.zeros(N_samples, dtype=complex)

            # D. 添加噪声
            # 假设单通道噪声功率为 1，经过 64 路合成后，噪声功率增加 N 倍，信号增加 N^2 倍
            # 我们的 array_gain 是归一化的 (最大为1)，所以这里的噪声应该相对小
            # 为了模拟真实情况，我们在合成后的信号上加噪声
            # 设定合成后的 SNR = 20dB (当对准目标时)
            noise_power = 0.1  # 调节这个值改变信噪比
            noise = (np.random.randn(N_samples) + 1j * np.random.randn(N_samples)) * np.sqrt(noise_power / 2)

            # 最终信号 (合成后)
            frame_data[beam_idx, pulse_idx, :] = echo_pulse + noise

            # 记录绘图数据
            if frame_idx == 0 and pulse_idx == 0:
                # 记录一个“对准目标”的波束回波
                # 找最接近 30 度的波束索引
                if abs(np.rad2deg(current_beam_angle) - theta_target_deg) < 1.0:
                    demo_signal_hit = frame_data[beam_idx, pulse_idx, :].copy()
                    hit_beam_idx = beam_idx
                # 记录一个“偏离目标”的波束回波 (比如第0个波束 -60度)
                if beam_idx == 0:
                    demo_signal_miss = frame_data[beam_idx, pulse_idx, :].copy()

            # 更新时间
            global_time += Tp

    # 保存当前帧
    # 格式: frame_XX.npy
    filename = os.path.join(output_dir, f'frame_{frame_idx:03d}.npy')
    np.save(filename, frame_data)

print(f"\n所有 64 帧数据生成完毕，已保存至 {output_dir}")

# ==========================================
# 4. 数据检查与绘图
# ==========================================
plt.figure(figsize=(12, 8))

# 时间轴
t_axis = np.arange(N_samples) / fs * 1e6  # us

# 图1: 对准目标的波束回波 (第30度附近)
plt.subplot(2, 1, 1)
if demo_signal_hit is not None:
    plt.plot(t_axis, np.real(demo_signal_hit), label='Real')
    plt.plot(t_axis, np.abs(demo_signal_hit), 'r--', alpha=0.7, label='Envelope')
    plt.title(f'Echo Signal (Beam aligned to {theta_target_deg}°)')
    plt.xlabel('Time (us)')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True)
    # 标出预期的回波位置
    expected_delay = 2 * R_start / c * 1e6
    plt.axvline(x=expected_delay, color='g', linestyle=':', label='True Range')
else:
    plt.title("未找到对准目标的波束 (检查目标角度设置)")

# 图2: 偏离目标的波束回波 (第0个波束 -60度)
plt.subplot(2, 1, 2)
if demo_signal_miss is not None:
    plt.plot(t_axis, np.real(demo_signal_miss), color='gray', alpha=0.7)
    plt.title(f'Echo Signal (Beam aligned to -60° - Noise Only)')
    plt.xlabel('Time (us)')
    plt.ylabel('Amplitude')
    plt.grid(True)
    plt.ylim([-2, 2])  # 固定刻度以便对比

plt.tight_layout()
plt.show()