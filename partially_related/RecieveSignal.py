import numpy as np
import matplotlib.pyplot as plt
import os


# ===============================
# 1. 参数定义与环境准备
# ===============================
class RadarSystem:
    def __init__(self):
        # 物理常量
        self.c = 3e8
        self.fc = 35e9  # 35GHz
        self.lambda_ = self.c / self.fc

        # 阵列与波形
        self.M = 64  # 阵元数
        self.d = self.lambda_ / 2  # 间距
        self.Fs = 600e6  # 采样率
        self.Tp = 40e-6  # 脉宽
        self.L = int(self.Tp * self.Fs)  # 快时间点数 24000

        # 关键补充量 (上一轮讨论确定)
        self.PRI = 60e-6  # 脉冲重复间隔 60us
        self.num_chirps = 64  # 观测脉冲数 P

        # 目标参数: [角度(deg), 距离(m), 速度(m/s), 幅度(RCS)]
        # 速度定义: 正值表示靠近雷达 (source: 175)
        self.targets = [
            {'angle': -30, 'range': 500, 'vel': 10, 'rcs': 1.0},
            {'angle': 15, 'range': 1000, 'vel': 20, 'rcs': 0.8},
            {'angle': 50, 'range': 700, 'vel': 30, 'rcs': 1.2}
        ]


sys = RadarSystem()


# ===============================
# 2. 辅助函数
# ===============================
def get_steering_vector(theta_deg, M, d, wavelength):
    """计算导向矢量 a(theta)"""
    theta_rad = np.deg2rad(theta_deg)
    k = 2 * np.pi / wavelength
    n = np.arange(M).reshape(-1, 1)
    phase = 1j * k * d * np.sin(theta_rad) * n
    return np.exp(phase)


def load_or_generate_transmit_signal(cfg):
    """
    尝试加载上一轮保存的发射波形Y。
    如果不存在，则生成一个简易版(全正交)用于测试。
    """
    path = 'output/transmit_data_chirp_0.npy'
    if os.path.exists(path):
        data = np.load(path, allow_pickle=True).item()
        print("成功加载本地发射波形数据。")
        return data['Y']
    else:
        print("未找到发射波形文件，正在生成临时正交波形用于演示...")
        # 生成简单的正交编码 + LFM
        S = (np.random.randn(cfg.M, cfg.L) + 1j * np.random.randn(cfg.M, cfg.L)) / np.sqrt(2)
        t = np.linspace(-cfg.Tp / 2, cfg.Tp / 2, cfg.L)
        lfm = np.exp(1j * np.pi * (150e6 / cfg.Tp) * t ** 2)
        return S * lfm[np.newaxis, :]


# ===============================
# 3. 核心回波生成逻辑
# ===============================
def generate_received_cube(sys, Y_tx):
    """
    生成接收数据立方体
    输入: Y_tx (M x L) 发射波形矩阵
    输出: Rx_Cube (M x L x P) 接收回波3D张量
    """
    # 初始化接收立方体: [接收阵元, 快时间, 慢时间]
    # 使用 complex64 节省内存，如精度要求高可用 complex128
    Rx_Cube = np.zeros((sys.M, sys.L, sys.num_chirps), dtype=np.complex64)

    print(f"开始生成回波... 总脉冲数: {sys.num_chirps}")

    # --- 慢时间循环 (Chirp by Chirp) ---
    for p in range(sys.num_chirps):
        # 当前慢时间时刻
        t_slow = p * sys.PRI

        # 初始化当前脉冲的接收矩阵 (M x L)
        Y_pulse_sum = np.zeros((sys.M, sys.L), dtype=np.complex64)

        # --- 目标循环 (叠加每个目标的回波) ---
        for tgt in sys.targets:
            # 1. 更新目标物理状态
            # R(t) = R0 - v * t (正速度为靠近，距离减小)
            current_range = tgt['range'] - tgt['vel'] * t_slow

            # 2. 计算延迟 (Delay)
            tau = 2 * current_range / sys.c
            delay_samples = int(np.round(tau * sys.Fs))

            # 边界检查: 如果目标太远超出采样窗，或者是负距离，则忽略
            if delay_samples >= sys.L or delay_samples < 0:
                continue

            # 3. 计算多普勒相位 (Doppler)
            # fd = 2v / lambda
            fd = 2 * tgt['vel'] / sys.lambda_
            # 慢时间相位项
            phase_doppler = np.exp(1j * 2 * np.pi * fd * t_slow)

            # 4. 计算收发导向矢量 (Steering Vectors)
            # 假设收发共用阵列，且位置重合
            a_tx = get_steering_vector(tgt['angle'], sys.M, sys.d, sys.lambda_)
            a_rx = a_tx  # 收发同址

            # 5. 信号合成
            # 步骤A: 发射波束形成 (Project Tx signal to target direction)
            # Scalar signal at target = a_tx^T * Y_tx
            # (1 x M) @ (M x L) -> (1 x L)
            sig_at_target = a_tx.T @ Y_tx

            # 步骤B: 模拟时延 (Time Shift)
            # 物理上: 信号整体右移，左侧补零
            sig_delayed = np.zeros_like(sig_at_target)
            sig_delayed[:, delay_samples:] = sig_at_target[:, :sys.L - delay_samples]

            # 步骤C: 接收波束形成与参数加权
            # Y_rx_component = beta * exp(j*phi) * a_rx * sig_delayed
            # (M x 1) * (1 x L) -> (M x L)

            # 综合反射系数: RCS * 多普勒相位 * 传播衰减(可选，此处简化为1/R^4或仅用RCS)
            complex_amp = tgt['rcs'] * phase_doppler

            # 利用广播机制生成回波
            Y_echo = complex_amp * (a_rx @ sig_delayed)

            # 累加到当前脉冲
            Y_pulse_sum += Y_echo

        # 存入数据立方体
        Rx_Cube[:, :, p] = Y_pulse_sum

        if (p + 1) % 10 == 0:
            print(f"已处理脉冲: {p + 1}/{sys.num_chirps}")

    return Rx_Cube


# ===============================
# 4. 执行与验证
# ===============================
if __name__ == "__main__":
    # 加载发射波形
    Y_tx = load_or_generate_transmit_signal(sys)

    # 生成接收数据
    Rx_data_cube = generate_received_cube(sys, Y_tx)

    # 保存接收数据供后续处理
    if not os.path.exists('output'):
        os.makedirs('output')
    np.save('output/received_data_cube.npy', Rx_data_cube)
    print(f"接收数据立方体已保存，维度: {Rx_data_cube.shape} (Rx, FastTime, SlowTime)")

    # --- 简单可视化验证 ---
    # 画出第0个脉冲、第0个阵元的时域幅度，检查是否有三个波峰
    plt.figure(figsize=(12, 4))
    pulse_0_ant_0 = np.abs(Rx_data_cube[0, :, 0])
    time_axis = np.arange(sys.L) / sys.Fs * 1e6  # us

    plt.plot(time_axis, pulse_0_ant_0)
    plt.title('Received Signal Amplitude (Chirp 0, Antenna 0)')
    plt.xlabel('Time (us)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    # 标记理论延迟位置
    for tgt in sys.targets:
        tau_us = (2 * tgt['range'] / sys.c) * 1e6
        plt.axvline(x=tau_us, color='r', linestyle='--', alpha=0.5, label=f'True Delay {tgt["range"]}m')

    plt.legend()
    plt.savefig('output/received_echo_check.png')
    print("回波时域验证图已保存至 output/received_echo_check.png")