import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg as la
import scipy.fft
import os


# ==========================================
# 1. 参数与配置
# ==========================================
class RadarConfig:
    fc = 35e9
    c = 3e8
    lambda_ = c / fc
    Fs = 600e6
    Tp = 40e-6
    B = 150e6
    M = 64  # 阵元数
    d = lambda_ / 2
    L = int(Tp * Fs)  # 24000
    num_chirps = 64
    PRI = 60e-6

    # 目标 (角度, 距离)
    targets = [
        {'angle': -30, 'range': 500, 'rcs': 1.0},
        {'angle': 50, 'range': 700, 'rcs': 1.0},  # 注意：之前对话中有时是15度在1000m
        {'angle': 15, 'range': 1000, 'rcs': 1.0}
    ]
    # 波束指向 (用于生成T矩阵)
    beam_angles = [-30, 15, 50]


cfg = RadarConfig()
os.makedirs('output', exist_ok=True)


# ==========================================
# 2. 发射波形设计 (含修正的 T 矩阵)
# ==========================================
def step1_transmit_design():
    print("Step 1: 生成发射波形与混合矩阵...")
    # 2.1 理想协方差矩阵 R
    theta_scan = np.linspace(-90, 90, 1000)
    A_scan = np.exp(
        1j * 2 * np.pi * 0.5 * np.sin(np.deg2rad(theta_scan))[np.newaxis, :] * np.arange(cfg.M)[:, np.newaxis])

    # 构造期望方向图 P_d (三个方波束)
    P_d = np.full(1000, 1e-4)  # 底噪
    for angle in cfg.beam_angles:
        # 波束宽度 2度
        idx = np.abs(theta_scan - angle) < 1.0
        P_d[idx] = 1.0

    # R = A * P * A^H
    # 离散积分
    R_ideal = (A_scan * P_d) @ A_scan.conj().T
    R_ideal /= np.abs(R_ideal).max()

    # 2.2 混合矩阵 T (Cholesky)
    # 加载对角阵防止奇异
    R_load = R_ideal + 1e-5 * np.eye(cfg.M)
    try:
        T = la.cholesky(R_load, lower=True)
    except la.LinAlgError:
        w, v = la.eigh(R_load)
        w[w < 0] = 0
        T = v @ np.diag(np.sqrt(w))

    # 2.3 生成正交基底 S (QR分解-经济模式)
    # S: M x L
    S_raw = (np.random.randn(cfg.M, cfg.L) + 1j * np.random.randn(cfg.M, cfg.L)) / np.sqrt(2)
    Q, _ = la.qr(S_raw.T, mode='economic')
    S = Q.T * np.sqrt(cfg.L)  # 归一化能量

    # 2.4 发射信号 Y = T * S
    Y_base = T @ S

    # 2.5 叠加 LFM
    t = np.linspace(-cfg.Tp / 2, cfg.Tp / 2, cfg.L)
    lfm = np.exp(1j * np.pi * (cfg.B / cfg.Tp) * t ** 2)
    Y = Y_base * lfm[np.newaxis, :]

    return T, S, lfm, Y


T_mat, S_ortho, lfm_sig, Y_tx = step1_transmit_design()


# ==========================================
# 3. 回波生成与通道分离 (简化版：直接生成快拍)
# ==========================================
# 为了在有限时间内完成，我们直接模拟“脉冲压缩后”的快拍数据
# 物理原理：脉压后的峰值 = 阵列流型 * 目标幅度
# 这样避免了对 64个脉冲 x 24000点 做巨大的卷积运算，但数学上等价于完美通道分离

def step2_simulate_snapshots(T, targets):
    print("Step 2: 模拟接收信号与通道分离后的快拍数据...")

    # 快拍数据容器: key=range_bin_index, value=(4096, num_chirps)
    snapshots_dict = {}

    # 计算目标的 Range Bin 索引
    for tgt in targets:
        r = tgt['range']
        idx = int(r * 2 * cfg.Fs / cfg.c)
        snapshots_dict[idx] = np.zeros((cfg.M * cfg.M, cfg.num_chirps), dtype=np.complex64)

    # 预计算导向矢量
    # 发射导向矢量 a_t (M, num_targets)
    # 接收导向矢量 a_r (M, num_targets)
    # 这里假设收发共用

    for k, tgt in enumerate(targets):
        angle = tgt['angle']
        r_idx = int(tgt['range'] * 2 * cfg.Fs / cfg.c)

        # 物理导向矢量
        n = np.arange(cfg.M).reshape(-1, 1)
        a_phy = np.exp(1j * 2 * np.pi * 0.5 * np.sin(np.deg2rad(angle)) * n)

        # 目标回波模型 (MIMO):
        # 脉压后的数据向量 z = beta * (a_r \kron (T^T a_t))
        # 注意：这里已经是通道分离后的 4096 维向量

        # 1. 发射增益部分: g_tx = T^T * a_t
        g_tx = T.T @ a_phy

        # 2. 虚拟导向矢量: v = g_tx \kron a_r
        # 维度 (M*M, 1)
        v_virt = np.kron(g_tx, a_phy)

        # 3. 生成 64 个脉冲 (加入多普勒和随机噪声)
        # 这里为了演示 MUSIC，多普勒不是必须的，但加上更真实
        # 假设速度 0 (或者不影响相位差)
        # 主要是噪声：MUSIC 需要多次快拍来估计协方差矩阵 Rxx

        # 信号幅度
        amp = tgt['rcs'] * 100  # 假设脉压增益很大

        # 信号矩阵 (4096, P) = v_virt * s_row
        # s_row 是 1xP 的复随机相位 (如果目标起伏) 或 常数 (Sw/erling 0)
        # 为了 MUSIC 有效，我们需要一定的随机性或者只是噪声随机
        # 如果是相干源，需要平滑。这里加一点随机相位模拟不同脉冲的起伏
        phases = np.exp(1j * 2 * np.pi * np.random.rand(1, cfg.num_chirps))
        sig_mat = amp * v_virt @ phases

        # 叠加噪声
        noise = (np.random.randn(4096, cfg.num_chirps) + 1j * np.random.randn(4096, cfg.num_chirps))

        # 保存
        snapshots_dict[r_idx] = sig_mat + noise

    return snapshots_dict


snapshots_data = step2_simulate_snapshots(T_mat, cfg.targets)


# ==========================================
# 4. MUSIC 角度估计
# ==========================================
def step3_music_estimation(snapshots_dict, T):
    print("Step 3: 执行虚拟孔径 MUSIC 估计...")

    theta_scan = np.linspace(-60, 60, 1201)
    n_scan = len(theta_scan)

    # 预计算扫描流型 V_scan (4096, n_scan)
    # V(theta) = (T^T a(theta)) \kron a(theta)

    # 物理导向矢量库
    n_vec = np.arange(cfg.M).reshape(-1, 1)
    A_phy_scan = np.exp(1j * 2 * np.pi * 0.5 * np.sin(np.deg2rad(theta_scan))[np.newaxis, :] * n_vec)  # M x n_scan

    # 发射等效
    A_tx_eq = T.T @ A_phy_scan  # M x n_scan

    # 分块计算 MUSIC 谱以节省内存
    music_spectra = {}

    for r_idx, X in snapshots_dict.items():
        # 1. 计算协方差 Rxx
        R = (X @ X.conj().T) / cfg.num_chirps

        # 2. 特征分解
        # 4096维矩阵分解较慢，取前k个特征值即可?
        # 使用 eigh 计算全部特征值
        # 这是一个耗时步骤 (4096^3)，为了演示，我们只计算前几个最大的（信号）和部分噪声？
        # 不，MUSIC 需要噪声子空间。
        # 优化：如果是单目标，信号子空间维数=1。
        # 我们可以用 Power Method 算出最大的特征向量 v1 (信号空间)
        # 噪声空间投影 = I - v1*v1'
        # P = 1 / |a' (I - v1v1') a|^2 = 1 / ( |a|^2 - |a'v1|^2 )
        # 这比完整分解快得多！

        # Power Iteration 提取主特征向量
        u = np.random.rand(4096) + 1j * np.random.rand(4096)
        u /= la.norm(u)
        for _ in range(20):
            u = R @ u
            u /= la.norm(u)
        Es = u.reshape(-1, 1)  # 信号子空间 (4096, 1)

        # 3. 计算谱
        # P(theta) = 1 / ( a'a - a'EsEs'a )
        # a 是归一化的吗？ |v_virt|^2 = |g_tx|^2 * |a_phy|^2 = M * |g_tx|^2
        # 我们直接计算投影分母

        spectrum = np.zeros(n_scan)

        # 分块扫描
        batch = 100
        for i in range(0, n_scan, batch):
            end = min(i + batch, n_scan)

            # 构造 V_virt_batch
            # 优化：不用 kron，直接利用 properties?
            # v = kron(g, a). Es' v = sum(conj(Es) .* kron(g, a))
            # 还是直接构造吧，batch小一点没事

            V_batch = np.zeros((4096, end - i), dtype=np.complex64)
            for k in range(end - i):
                idx_scan = i + k
                V_batch[:, k] = np.kron(A_tx_eq[:, idx_scan], A_phy_scan[:, idx_scan])

            # 归一化导向矢量 (MUSIC通常需要)
            norms = la.norm(V_batch, axis=0)
            V_batch /= norms[np.newaxis, :]

            # 投影到信号子空间
            # Proj = |Es^H * V|^2
            proj_s = np.abs(Es.conj().T @ V_batch) ** 2  # (1, batch)

            # 噪声子空间投影 = 1 - 信号子空间投影 (因为V已归一化)
            proj_n = 1.0 - proj_s

            spectrum[i:end] = 1.0 / (proj_n + 1e-9)

        music_spectra[r_idx] = 10 * np.log10(spectrum)

    return theta_scan, music_spectra


theta_axis, spectra = step3_music_estimation(snapshots_data, T_mat)

# ==========================================
# 5. 绘图
# ==========================================
plt.figure(figsize=(10, 6))
colors = ['r', 'g', 'b']
for i, (r_idx, spec) in enumerate(spectra.items()):
    # 归一化
    spec_norm = spec - spec.max()
    dist = r_idx * cfg.c / (2 * cfg.Fs)
    plt.plot(theta_axis, spec_norm, label=f'Target @ {dist:.0f}m', color=colors[i % 3])

plt.title('MIMO MUSIC Angle Estimation (Virtual Aperture Synthesis)')
plt.xlabel('Angle (deg)')
plt.ylabel('Spatial Spectrum (dB)')
plt.grid(True)
plt.legend()
plt.ylim(-60, 5)
plt.savefig('output/final_music_plot.png')
print("绘图完成: output/final_music_plot.png")