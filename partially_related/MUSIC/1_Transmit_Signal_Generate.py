import numpy as np
import matplotlib.pyplot as plt
import os


# [cite_start]--- 1. 系统参数配置 [cite: 4, 21, 40, 41] ---
class RadarConfig:
    def __init__(self):
        self.fc = 35e9  # 载频 35GHz
        self.B = 150e6  # 带宽 150MHz
        self.Tp = 40e-6  # 脉宽 40us
        self.Fs = 600e6  # 采样率 600MHz
        self.M = 64  # 发射阵元数
        self.c = 3e8  # 光速

        # 导出参数
        self.L = int(self.Tp * self.Fs)  # 快时间采样点数 [cite: 43]
        self.lambda_ = self.c / self.fc
        self.d = self.lambda_ / 2  # 半波长间距


config = RadarConfig()


# --- 2. 核心算法函数 ---

def get_steering_vector(theta_rad, M):
    """
    [cite_start]生成导向矢量 a(theta) [cite: 28]
    theta_rad: 角度 (弧度)
    M: 阵元数
    """
    n = np.arange(M).reshape(-1, 1)
    # a(phi) = [1, exp(j*pi*sin(phi)), ..., exp(j*(M-1)*pi*sin(phi))].T
    return np.exp(1j * np.pi * n * np.sin(theta_rad))


def synthesize_covariance_matrix(beam_params, config):
    """
    [cite_start]根据波束参数合成理想协方差矩阵 R [cite: 32-42]
    beam_params: list of tuples [(center_deg, width_deg), ...]
    """
    # 角度空间离散化 (用于数值积分)
    phi_grid = np.linspace(-90, 90, 1801)  # 0.1度分辨率
    phi_rad = np.deg2rad(phi_grid)

    # [cite_start]构建期望功率谱 Pd(phi) [cite: 30]
    Pd = np.zeros_like(phi_grid)
    for center, width in beam_params:
        # 在 center +/- width/2 范围内设为1
        mask = (phi_grid >= (center - width / 2)) & (phi_grid <= (center + width / 2))
        Pd[mask] = 1.0

    # 积分合成 R = sum( Pd * a * a^H )
    R = np.zeros((config.M, config.M), dtype=complex)

    # 这一步可以向量化加速，但为了清晰展示数学原理使用循环或简化的矩阵乘法
    # R approx sum over m of (Pd[m] * a(phi_m) * a(phi_m)^H) * d_phi
    # 实际上由于是波形设计，通常只关注相对值，最后归一化能量即可

    for i, phi in enumerate(phi_rad):
        if Pd[i] > 0:
            a = get_steering_vector(phi, config.M)
            R += Pd[i] * (a @ a.T.conj())

    # [cite_start]对角加载防止奇异 [cite: 221]
    R = R + 1e-4 * np.eye(config.M)

    # 归一化，使得最大元素幅值为1 (可选，便于量化)
    R = R / np.max(np.abs(R))

    return R, Pd, phi_grid


def generate_orthogonal_basis(M, L):
    """
    [cite_start]生成正交基底矩阵 S (M x L) [cite: 46-54]
    """
    # 1. 生成初始随机相位矩阵
    # [cite_start]文档[cite: 52]指出通常 L >> M，对行向量做Gram-Schmidt
    # 利用QR分解实现：S_raw.T = Q * R，取 Q.T 作为正交基底

    np.random.seed(42)  # 固定随机种子以便复现
    Phi = np.random.uniform(0, 2 * np.pi, (M, L))
    S_raw = np.exp(1j * Phi)

    # QR分解 (对 S_raw 的转置进行分解)
    # S_raw.T (L x M) -> Q (L x M), R (M x M)
    Q, _ = np.linalg.qr(S_raw.T, mode='reduced')

    # 此时 Q 的列是正交的，即 Q^H Q = I
    # 我们需要的 S 的行是正交的，取 S = Q.T
    # 验证: S S^H = Q.T (Q.T)^H = Q.T Q_conj = (Q^H Q)^T = I (满足正交性)
    S_orth = Q.T

    # [cite_start]能量归一化: 文档 [cite: 45] 要求 (1/L) S S^H = I_M
    # 上面的 Q 满足 Q^H Q = I, 意味着 S S^H = I.
    # 但为了符合功率定义，通常会让每个元素的模约为1。
    # 这里我们严格遵循文档公式：S_orth 已经满足 S S^H = I (即单位阵)
    # 如果要满足 (1/L) S S^H = I，需要乘以 sqrt(L)
    S_orth = S_orth * np.sqrt(L)

    return S_orth


def generate_tx_waveforms(R, S, config):
    """
    [cite_start]波形混合与调制 [cite: 56-68]
    """
    # 1. Cholesky 分解得到混合矩阵 T
    # R = T T^H
    try:
        T = np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        print("警告: 矩阵R非正定，尝试增加对角加载")
        R_fix = R + 1e-2 * np.eye(config.M)
        T = np.linalg.cholesky(R_fix)

    # [cite_start]2. 波形混合 X_corr = T * S [cite: 60]
    # (64x64) * (64x24000) -> (64x24000)
    X_corr = T @ S

    # [cite_start]3. LFM 调制 [cite: 64, 68]
    t = np.linspace(-config.Tp / 2, config.Tp / 2, config.L)
    k_slope = config.B / config.Tp
    c_lfm = np.exp(1j * np.pi * k_slope * t ** 2).reshape(1, -1)  # (1 x L)

    # 逐元素相乘广播
    Y_tx = X_corr * c_lfm

    return Y_tx, T, c_lfm


# --- 3. 主执行流程 ---

# [cite_start]设定波束参数 [cite: 224] (参考文档中的仿真设置)
# 3个波束：[-30度, 3度宽], [15度, 5度宽], [50度, 1度宽]
beam_params = [
    (-30, 3),
    (15, 5),
    (50, 1)
]

print("1. 合成协方差矩阵 R...")
R_matrix, Pd_ideal, phi_axis = synthesize_covariance_matrix(beam_params, config)

print("2. 生成正交基底 S (Gram-Schmidt)...")
S_basis = generate_orthogonal_basis(config.M, config.L)

print("3. 生成部分相关发射波形 Y_tx...")
Y_tx, T_matrix, LFM_chirp = generate_tx_waveforms(R_matrix, S_basis, config)

print(f"   发射信号矩阵维度: {Y_tx.shape} (M x L)")
print(f"   混合矩阵维度 T: {T_matrix.shape}")

# --- 4. 数据保存 [关键步骤] ---
save_dir = './radar_sim_data'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

save_path = os.path.join(save_dir, 'step1_tx_data.npz')
np.savez(save_path,
         # 系统参数
         fc=config.fc, Fs=config.Fs, Tp=config.Tp, B=config.B, M=config.M, c=config.c,
         lambda_=config.lambda_, L=config.L,
         # 中间变量 (下一步仿真必须)
         R_matrix=R_matrix,
         T_matrix=T_matrix,  # 用于MUSIC导向矢量修正
         S_basis=S_basis,  # 用于接收端匹配滤波
         LFM_chirp=LFM_chirp,  # 用于构建参考信号
         Y_tx=Y_tx,  # 用于物理层回波卷积(可选)
         # 调试信息
         beam_params=np.array(beam_params),
         phi_axis=phi_axis,
         Pd_ideal=Pd_ideal
         )

print(f"数据已保存至: {save_path}")

# --- 5. 简单验证绘图 (可选) ---
plt.figure(figsize=(10, 4))
plt.subplot(121)
plt.imshow(np.abs(R_matrix), cmap='viridis')
plt.title("Covariance Matrix R (Amplitude)")
plt.colorbar()

plt.subplot(122)
# 计算发射方向图验证波束形成效果
# P(theta) = a(theta)^H * R * a(theta)
beampattern = []
scan_angles = np.linspace(-90, 90, 361)
for ang in scan_angles:
    a = get_steering_vector(np.deg2rad(ang), config.M)
    p = a.T.conj() @ R_matrix @ a
    beampattern.append(10 * np.log10(np.abs(p).item()))

plt.plot(scan_angles, beampattern)
plt.xlabel("Angle (deg)")
plt.ylabel("Power (dB)")
plt.title("Synthesized Transmit Beampattern")
plt.grid(True)
plt.tight_layout()
plt.show()