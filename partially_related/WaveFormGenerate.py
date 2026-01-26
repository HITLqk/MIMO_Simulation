import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
import os


# ===============================
# 1. 系统参数设定
# ===============================
class RadarConfig:
    def __init__(self):
        # 物理常量
        self.c = 3e8
        self.fc = 35e9  # 载频 35GHz [cite: 4]
        self.lambda_ = self.c / self.fc

        # 阵列参数
        self.M = 64  # 阵元数 [cite: 4]
        self.d = self.lambda_ / 2  # 阵元间距 [cite: 26]

        # 波形参数
        self.B = 150e6  # 带宽 150MHz [cite: 4]
        self.Tp = 40e-6  # 脉宽 40us [cite: 4]
        self.Fs = 600e6  # 采样率 600MHz [cite: 4]

        # 计算采样点数 L = Tp * Fs
        self.L = int(self.Tp * self.Fs)  # 24000点 [cite: 43]

        # 目标/波束参数 (用户指定)
        # 目标角度 (度)
        self.target_angles = np.array([-30, 15, 50])
        # 波束宽度 (度), 设定为2度
        self.beam_width = 2.0

        # 算法参数
        self.epsilon = 1e-4  # 对角加载系数，用于保证R满秩


config = RadarConfig()


# ===============================
# 2. 核心函数实现
# ===============================

def get_steering_vector(theta_deg, M, d, wavelength):
    """
    生成导向矢量 a(theta)
    公式: a = [1, exp(j*k*d*sin), ...]^T [cite: 27]
    """
    theta_rad = np.deg2rad(theta_deg)
    k = 2 * np.pi / wavelength
    n = np.arange(M)
    # 保持维度为 (M, 1) 或 (M, N_angles)
    if isinstance(theta_rad, np.ndarray):
        phase = 1j * k * d * np.sin(theta_rad)
        return np.exp(np.outer(n, phase))  # M x N
    else:
        phase = 1j * k * d * np.sin(theta_rad) * n
        return np.exp(phase).reshape(-1, 1)


def synthesis_covariance_matrix(cfg):
    """
    步骤1 & 2: 合成理想协方差矩阵 R
    原理: R = integral( P(phi) * a(phi) * a(phi)^H ) [cite: 32]
    """
    # 离散化角度空间用于积分 (-90 到 90 度)
    phi_grid = np.linspace(-90, 90, 2000)

    # 构建期望功率谱 P_d(phi) [cite: 29]
    P_d = np.zeros_like(phi_grid)

    # 叠加矩形窗
    for theta in cfg.target_angles:
        # 找到在波束宽度范围内的索引
        indices = np.abs(phi_grid - theta) <= (cfg.beam_width / 2)
        P_d[indices] = 1.0

    # 添加底噪 (对角加载的物理等效)，防止秩亏
    # 如果P_d仅在三个点有值，R的秩仅为3，会导致MIMO自由度丢失
    P_d += cfg.epsilon

    # 计算 R (利用矩阵乘法加速积分求和)
    # A_mat: M x N_grid
    A_mat = get_steering_vector(phi_grid, cfg.M, cfg.d, cfg.lambda_)

    # R = A * diag(P_d) * A^H
    # 这里包含了一个隐含的 d_phi 因子，但对相关系数归一化后不影响
    R = A_mat @ np.diag(P_d) @ A_mat.conj().T

    # 归一化，使得对角线元素(功率)为1 (可选，但推荐)
    R = R / np.max(np.abs(np.diag(R)))

    return R, phi_grid, P_d


def generate_orthogonal_basis(M, L):
    """
    步骤4: 构建正交基底矩阵 S
    方法: 生成随机噪声并进行QR分解/Gram-Schmidt正交化 [cite: 46-49]
    """
    # 1. 生成随机初始矩阵 (M x L)
    # 使用复高斯随机噪声
    S_raw = (np.random.randn(M, L) + 1j * np.random.randn(M, L)) / np.sqrt(2)

    # 2. 正交化 (QR分解)
    # 这里的QR通常是对列向量正交，所以我们转置一下: L x M
    Q, _ = np.linalg.qr(S_raw.T)

    # 取转置回来: M x L
    # Q的列是正交的，所以S的行是正交的
    S = Q.T

    # 3. 能量归一化: 使得 1/L * S * S^H = I
    # QR分解后的Q满足 Q^H Q = I. 也就是 S S^H = I.
    # 我们需要幅度适配，通常让每个采样点模值为1左右，或者保持总能量
    # 这里直接使用QR结果，行范数为1。为了适配发射功率，可以放大 sqrt(L)
    S = S * np.sqrt(L)

    return S


def generate_transmit_waveform(R, S, cfg):
    """
    步骤3, 5, 6: 生成最终发射波形 Y
    """
    # --- 步骤 3: 混合矩阵提取 (Cholesky分解) [cite: 13, 55] ---
    try:
        # R = T * T^H
        T = la.cholesky(R, lower=True)
    except la.LinAlgError:
        print("警告: 矩阵非正定，尝试加强对角加载")
        R_fixed = R + 1e-3 * np.eye(cfg.M)
        T = la.cholesky(R_fixed, lower=True)

    # --- 步骤 5: 波形混合  ---
    # X_corr = T * S
    # 结果: 64 x 24000，此时各行信号已具有相关性
    X_corr = T @ S

    # --- 步骤 6: LFM 调制 [cite: 61, 65] ---
    # 生成时域LFM信号 c(t)
    t = np.linspace(-cfg.Tp / 2, cfg.Tp / 2, cfg.L)
    # LFM相位: pi * (B/Tp) * t^2
    k_lfm = cfg.B / cfg.Tp
    c_t = np.exp(1j * np.pi * k_lfm * t ** 2)

    # 逐行相乘 (Broadcasting)
    # Y的每一行都是: 混合后的基带信号 * LFM载波
    Y = X_corr * c_t[np.newaxis, :]

    return Y, T


# ===============================
# 3. 主程序与执行
# ===============================

if __name__ == "__main__":
    print("--- 开始生成MIMO雷达发射波形 ---")

    # 1. 计算协方差矩阵
    print(f"目标角度: {config.target_angles}")
    R_ideal, _, _ = synthesis_covariance_matrix(config)

    # 2. 生成正交基底
    print(f"生成正交基底 (尺寸 {config.M}x{config.L})...")
    S_ortho = generate_orthogonal_basis(config.M, config.L)

    # 验证正交性
    # orthogonality = (S_ortho @ S_ortho.conj().T) / config.L
    # print(f"正交性误差: {np.linalg.norm(orthogonality - np.eye(config.M))}")

    # 3. 生成发射波形
    print("执行波形混合与LFM调制...")
    Y_transmit, T_matrix = generate_transmit_waveform(R_ideal, S_ortho, config)

    print(f"生成的波形维度: {Y_transmit.shape}")

    # ===============================
    # 4. 验证: 绘制发射方向图
    # ===============================
    # 为了验证波形是否真的是多波束，我们计算生成波形的采样协方差矩阵的方向图
    R_sample = (Y_transmit @ Y_transmit.conj().T) / config.L

    theta_scan = np.linspace(-90, 90, 1000)
    A_scan = get_steering_vector(theta_scan, config.M, config.d, config.lambda_)

    # 计算波束图 P(theta) = a(theta)^H * R * a(theta)
    # 实际计算: sum(abs(a^H * Y)^2) 的等价形式
    pattern = np.zeros(len(theta_scan))
    for i in range(len(theta_scan)):
        a = A_scan[:, i:i + 1]
        val = a.conj().T @ R_sample @ a
        pattern[i] = np.abs(val.item())

    # 归一化并转dB
    pattern_db = 10 * np.log10(pattern / np.max(pattern))

    plt.figure(figsize=(10, 6))
    plt.plot(theta_scan, pattern_db, label='Generated Waveform Pattern')

    # 标记目标位置
    for angle in config.target_angles:
        plt.axvline(x=angle, color='r', linestyle='--', alpha=0.5, label=f'Target {angle}°')

    # 只显示第一个标签防止图例重复
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())

    plt.title('Transmit Beampattern Verification (MIMO Partially Correlated)')
    plt.xlabel('Angle (degree)')
    plt.ylabel('Normalized Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(True)

    # 保存图片
    if not os.path.exists('output'):
        os.makedirs('output')
    plt.savefig('output/transmit_pattern_check.png')
    print("方向图验证已保存至 output/transmit_pattern_check.png")
    # plt.show() # 如果在jupyter中运行可取消注释

    # ===============================
    # 5. 保存数据
    # ===============================
    # 保存内容:
    # 1. 发射波形 Y (64 x 24000) - 用于后续作为“真值”或用于回波生成
    # 2. 混合矩阵 T - 接收端如果做虚拟孔径处理可能需要 (公式132提及)
    # 3. 正交基底 S - 接收端匹配滤波必须使用 [cite: 108]

    save_path = 'output/transmit_data_chirp_0.npy'
    data_dict = {
        'Y': Y_transmit,  # 实际发射出去的IQ数据
        'S': S_ortho,  # 纯净正交基底(用于匹配滤波) [cite: 108]
        'T': T_matrix,  # 混合矩阵
        'LFM_ref': np.exp(
            1j * np.pi * (config.B / config.Tp) * np.linspace(-config.Tp / 2, config.Tp / 2, config.L) ** 2)  # LFM参考
    }

    np.save(save_path, data_dict)
    print(f"单次Chirp数据已保存至: {save_path}")
    print("字典包含键值: ['Y', 'S', 'T', 'LFM_ref']")