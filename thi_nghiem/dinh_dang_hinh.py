"""Cấu hình phông chữ và định dạng dấu phẩy thập phân cho hình vẽ."""
import matplotlib
import matplotlib.ticker as mticker

_goc = mticker.ScalarFormatter.__call__


def _goi(self, x, pos=None):
    return _goc(self, x, pos).replace('.', ',')


if getattr(mticker.ScalarFormatter.__call__, '__name__', '') != '_goi':
    mticker.ScalarFormatter.__call__ = _goi

def _co_phong(ten):
    from matplotlib import font_manager
    try:
        font_manager.findfont(font_manager.FontProperties(family=ten), fallback_to_default=False)
        return True
    except ValueError:
        return False


PHONG = [f for f in ('Liberation Serif', 'Times New Roman') if _co_phong(f)] or ['DejaVu Serif']
matplotlib.rcParams['mathtext.fontset'] = 'stix'


def phay(x, fmt='%.2f'):
    return (fmt % x).replace('.', ',')
