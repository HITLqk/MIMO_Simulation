import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.linalg as la


class MUSICEstimator:
    def __init__(self):
        # 基础参数
        self.c = 3e8
        self.fc = 35e9
        self.lambda_ = self.c / self.fc
        self.d = self.lambda_ / 2
        self.Fs = 600e6
        self.M = 64  # 发射/接收阵元数

        # 路径
        self.pc_dir = 'output/pulse_compressed'
        self.tx_file = 'output/transmit_data_chirp_0.npy'
        self.output_dir = 'output/angle_estimation'

        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # 加载混合矩阵 T (至关重要，来源: source 132, 194)
        if os.path.exists(self.tx_file):
            tx_data = np.load(self.tx_file, allow_pickle=True).item()
            self.T = tx_data['T']
            print("成功加载发射混合矩阵 T。")
        else:
            raise FileNotFoundError("找不到发射数据文件，无法获取混合矩阵 T。")

        # 待测目标的距离索引 (来自之前的测距步骤)
        # 500m -> 2000, 700m -> 2800, 1000m -> 4000
        self.target_bins = {
            'Target 1 (500m)': 2000,
            'Target 2 (700m)': 2800,
            'Target 3 (1000m)': 4000
        }

    def get_steering_vector(self, theta_deg):
        """生成物理阵列导向矢量 a(theta)"""
        theta_rad = np.deg2rad(theta_deg)
        k = 2 * np.pi / self.lambda_
        n = np.arange(self.M).reshape(-1, 1)
        # a = exp(j * k * d * sin(theta) * n)
        return np.exp(1j * k * self.d * np.sin(theta_rad) * n)

    def compute_virtual_manifold(self, theta_scan):
        """
        生成 MIMO 虚拟流型矩阵 V_scan
        公式: v(theta) = (T.T @ a_tx) kron a_rx
        """
        N_scan = len(theta_scan)
        # 物理导向矢量 (M, N_scan)
        A_phy = np.zeros((self.M, N_scan), dtype=np.complex128)

        # 批量计算物理导向矢量
        k = 2 * np.pi / self.lambda_
        n = np.arange(self.M)
        for i, ang in enumerate(theta_scan):
            phase = 1j * k * self.d * np.sin(np.deg2rad(ang)) * n
            A_phy[:, i] = np.exp(phase)

        # 计算虚拟导向矢量
        # 1. 发射等效: A_tx_eq = T.T @ A_phy  (注意 source 194 中的转置)
        A_tx_eq = self.T.T @ A_phy

        # 2. 接收等效: A_rx = A_phy
        # 3. 克罗内克积: V_virt 维度 (4096, N_scan)
        # 为了速度，手动做 Khatri-Rao 积的变体
        V_virt = np.zeros((self.M * self.M, N_scan), dtype=np.complex128)

        print("正在构建虚拟阵列流型库...")
        for i in range(N_scan):
            a_tx = A_tx_eq[:, i:i + 1]
            a_rx = A_phy[:, i:i + 1]
            # Kronecker Product: (M,1) x (M,1) -> (M*M, 1)
            v = np.kron(a_tx, a_rx)
            V_virt[:, i] = v.flatten()

        return V_virt

    def estimate_angle(self):
        # 1. 准备数据
        num_pulses = 64
        # 容器: 存储每个目标的快拍数据 X [4096, P]
        snapshots = {k: np.zeros((4096, num_pulses), dtype=np.complex64) for k in self.target_bins}

        print("1. 读取特定距离单元的数据作为快拍(Snapshots)...")
        for p in range(num_pulses):
            file_path = os.path.join(self.pc_dir, f'pulse_{p:03d}.npy')
            data = np.load(file_path)  # (64, 64, L)

            # Flatten to (4096, L)
            data_flat = data.reshape(4096, -1)

            for name, idx in self.target_bins.items():
                snapshots[name][:, p] = data_flat[:, idx]

            if (p + 1) % 10 == 0: print(f"   读取进度: {p + 1}/{num_pulses}")

        # 2. 准备扫描角度
        theta_scan = np.linspace(-60, 60, 1201)  # 0.1度分辨率
        V_manifold = self.compute_virtual_manifold(theta_scan)  # (4096, 1201)

        # 3. 对每个目标执行 MUSIC
        plt.figure(figsize=(10, 8))

        for i, (name, X) in enumerate(snapshots.items()):
            print(f"\n正在处理 {name} ...")

            # --- 步骤 A: 计算协方差矩阵 Rxx ---
            # source 202: R = 1/P * sum(x * x^H)
            # Matrix form: R = 1/P * (X @ X^H)
            # 注意: X 是 (4096, 64)。R 是 (4096, 4096)。计算量较大。
            # 优化: 4096^2 float64 约 268MB，内存可接受。
            R = (X @ X.conj().T) / num_pulses

            # --- 步骤 B: 特征分解 ---
            print("   特征分解中...")
            eigvals, eigvecs = la.eigh(R)

            # 排序特征值 (从小到大)
            # 信号子空间对应大特征值，噪声子空间对应小特征值
            # 假设只有一个目标，信号子空间维数为 1，噪声子空间为 4095
            # 但为了稳健，我们取前 M_total - K 个作为噪声
            K_signal = 1
            Un = eigvecs[:, :-K_signal]  # 噪声子空间 (4096, 4095)

            # --- 步骤 C: 空间谱计算 ---
            # P(theta) = 1 / (v^H * Un * Un^H * v)
            # P(theta) = 1 / norm(Un^H * v)^2
            print("   计算空间谱...")

            # 投影: Project = Un.H @ V_manifold  -> (4095, 1201)
            # 这一步计算量大: 4095 * 4096 * 1201
            # 优化: 我们可以先计算 UnUnH = Un @ Un.T ? 不，那样变成 4096*4096 更慢
            # 直接计算 Projection
            Project = Un.conj().T @ V_manifold

            # 求模平方
            Denom = np.sum(np.abs(Project) ** 2, axis=0)
            P_music = 10 * np.log10(1.0 / (Denom + 1e-15))

            # 归一化
            P_music -= np.max(P_music)

            # 绘图
            plt.subplot(3, 1, i + 1)
            plt.plot(theta_scan, P_music, linewidth=1.5)
            plt.title(f'MUSIC Spectrum - {name}')
            plt.ylabel('Power (dB)')
            plt.grid(True)
            plt.xlim(-60, 60)

            # 标出峰值
            peak_idx = np.argmax(P_music)
            peak_angle = theta_scan[peak_idx]
            plt.axvline(peak_angle, color='r', linestyle='--')
            plt.text(peak_angle + 2, -5, f"{peak_angle:.1f}°", color='r', fontweight='bold')

            print(f"   估计角度: {peak_angle:.2f}°")

        plt.xlabel('Angle (degree)')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'music_results.png'))
        print(f"\n测角完成，结果已保存至 {self.output_dir}/music_results.png")


if __name__ == "__main__":
    estimator = MUSICEstimator()
    try:
        estimator.estimate_angle()
    except Exception as e:
        print(f"错误: {e}")