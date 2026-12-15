"""Mô hình kênh truyền LTE ETU và Yin [43], sinh bộ kênh theo SeedSequence."""
import numpy as np
from dataclasses import dataclass, field, replace

# Thông số kênh ETU (3GPP)
ETU_TRE_NS = np.array([0, 50, 120, 200, 230, 500, 1600, 2300, 5000], dtype=float)
ETU_CONG_SUAT_DB = np.array([-1, -1, -1, 0, 0, 0, -3, -5, -7], dtype=float)


def he_so_gamma(ber, he_so=1.5):
    """Hệ số khoảng cách SNR Gamma theo (2.9b)."""
    return -np.log(5.0 * ber) / he_so


@dataclass(frozen=True)
class KichBan:
    ten: str = 'lte'
    K: int = 10                      # số người dùng
    N: int = 48                      # số sóng mang con
    B: float = 10e6                  # [Hz]
    P_dbm: float = 43.1              # [dBm]
    N0_dbm_hz: float = -174.0        # [dBm/Hz]
    NF_db: float = 9.0               # [dB]
    ber: float = 1e-4
    he_so_gamma: float = 1.5
    khoang_cach_km: tuple = (0.3, 0.4, 0.5, 0.8, 1.0)
    sigma_che_khuat_db: float = 8.0
    mo_hinh_da_duong: str = 'ETU'    # 'ETU' hoặc 'YIN6'
    pmf_phi: tuple = ((1, 0.5), (2, 0.3), (4, 0.2))
    co_suy_hao: bool = True
    chuan_hoa_pdp: bool = True

    @property
    def P(self):
        return 10 ** ((self.P_dbm - 30) / 10)

    @property
    def gamma(self):
        return he_so_gamma(self.ber, self.he_so_gamma)

    @property
    def sigma2(self):
        return 10 ** ((self.N0_dbm_hz - 30) / 10) * (self.B / self.N) * 10 ** (self.NF_db / 10)


def kich_ban_lte(K=10, N=48, **kw):
    return KichBan(ten='lte', K=K, N=N, **kw)


def kich_ban_yin(K=16, N=64, ber=1e-6, N0_dbw_hz=-80.0, he_so=1.6, **kw):
    """Kịch bản kênh 6 nhánh Rayleigh của Yin [43]."""
    kw.setdefault('chuan_hoa_pdp', False)
    return KichBan(ten='yin', K=K, N=N, B=1e6, P_dbm=30.0, N0_dbm_hz=N0_dbw_hz + 30.0,
                   NF_db=0.0, ber=ber, he_so_gamma=he_so, khoang_cach_km=(1.0,),
                   sigma_che_khuat_db=0.0, mo_hinh_da_duong='YIN6', co_suy_hao=False, **kw)


def _dap_ung_tan_so(rng, kb, so_nguoi):
    """Đáp ứng tần số |H_k[n]|^2 (K x N) của kênh đa đường."""
    N = kb.N
    if kb.mo_hinh_da_duong == 'ETU':
        p = 10 ** (ETU_CONG_SUAT_DB / 10)
        p = p / p.sum()
        tau = ETU_TRE_NS * 1e-9
        # tần số trung tâm của từng sóng mang con
        f = (np.arange(N) - (N - 1) / 2) * (kb.B / N)
        a = (rng.standard_normal((so_nguoi, p.size)) + 1j * rng.standard_normal((so_nguoi, p.size))) * np.sqrt(p / 2)
        E = np.exp(-2j * np.pi * np.outer(tau, f))
        Hf = a @ E
    elif kb.mo_hinh_da_duong == 'YIN6':
        # PDP e^{-2l}, biến đổi FFT N điểm
        l = np.arange(6)
        p = np.exp(-2.0 * l)
        if kb.chuan_hoa_pdp:
            p = p / p.sum()
        a = (rng.standard_normal((so_nguoi, 6)) + 1j * rng.standard_normal((so_nguoi, 6))) * np.sqrt(p / 2)
        Hf = np.fft.fft(a, n=N, axis=1)
    else:
        raise ValueError(kb.mo_hinh_da_duong)
    return np.abs(Hf) ** 2


@dataclass
class TheHien:
    kb: KichBan
    H: np.ndarray        # (K, N) độ lợi kênh chuẩn hóa [1/W]
    phi: np.ndarray      # (K,) hệ số tỷ lệ
    d_km: np.ndarray
    che_khuat_db: np.ndarray
    chi_so: int = 0

    @property
    def K(self):
        return self.kb.K

    @property
    def N(self):
        return self.kb.N

    @property
    def P(self):
        return self.kb.P

    @property
    def B(self):
        return self.kb.B


def sinh_the_hien(kb, chi_so, hat_giong_goc=2026):
    """Sinh bộ kênh thứ chi_so của kịch bản kb."""
    ss = np.random.SeedSequence([hat_giong_goc, 1 if kb.ten == 'lte' else 2, kb.K, kb.N, chi_so])
    rng = np.random.default_rng(ss)
    K = kb.K
    if kb.co_suy_hao:
        d = rng.choice(np.array(kb.khoang_cach_km), size=K)
        pl_db = 128.1 + 37.6 * np.log10(d)
        psi = rng.normal(0.0, kb.sigma_che_khuat_db, size=K)
    else:
        d = np.ones(K)
        pl_db = np.zeros(K)
        psi = np.zeros(K)
    mp = _dap_ung_tan_so(rng, kb, K)
    g = 10 ** (-(pl_db + psi) / 10)[:, None] * mp
    H = g / (kb.sigma2 * kb.gamma)
    if kb.pmf_phi is None:
        phi = np.ones(K)
    else:
        gia_tri = np.array([v for v, _ in kb.pmf_phi], dtype=float)
        xs = np.array([p for _, p in kb.pmf_phi], dtype=float)
        phi = rng.choice(gia_tri, size=K, p=xs / xs.sum())
    return TheHien(kb=kb, H=H, phi=phi, d_km=d, che_khuat_db=psi, chi_so=chi_so)
