import numpy as np
import matplotlib.pyplot as plt
import PIL.Image as Image
from grain.sources import RandomAccessDataSource
from matplotlib.patches import Polygon
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas


def to_onehot(c, num_classes):
    code = np.zeros((num_classes,), dtype=np.int32)
    code[c] = 1.0
    return code


class FlagDataset(RandomAccessDataSource):
    def __init__(self, flags: str | list[str] = 'all', size=(32, 32)):
        if flags == 'all':
            flags = [(f(size[0]), c) for (c, f) in flag_gen_functions.items()]
        else:
            flags = [(f(size[0]), c) for (c, f) in flag_gen_functions.items() if c in flags]

        flags, countries = zip(*flags)
        country_codes = [to_onehot(i, len(countries)) for i in range(len(countries))]

        self.input_shape = 3, *size
        self.flags = np.asarray(flags)
        self.countries = np.asarray(countries)
        self.country_codes = np.asarray(country_codes)

    def __len__(self):
        return len(self.countries)

    def __getitem__(self, idx):
        return self.flags[idx].transpose(2, 0, 1), self.country_codes[idx]


def draw_flag_france(size):
    flag = np.ones((size, size, 3))
    w = size // 3
    flag[:, :w] = [0, 0, 1]  # Blue,
    flag[:, w:2*w] = [1, 1, 1]  # White,
    flag[:, 2*w:] = [1, 0, 0]  # Red,
    return flag


def draw_flag_germany(size):
    flag = np.zeros((size, size, 3))
    h = size // 3
    flag[:h] = [0, 0, 0]  # Black,
    flag[h:2*h] = [1, 0, 0]  # Red,
    flag[2*h:] = [1, 0.843, 0]  # Yellow,
    return flag


def draw_flag_japan(size):
    flag = np.ones((size, size, 3))  # White background,
    cy, cx = size // 2, size // 2
    r = size // 3
    Y, X = np.ogrid[:size, :size]
    mask = (X - cx)**2 + (Y - cy)**2 <= r**2
    flag[mask] = [1, 0, 0]
    return flag


def draw_flag_italy(size):
    flag = np.ones((size, size, 3))
    w = size // 3
    flag[:, :w] = [0, 1, 0]
    flag[:, w:2*w] = [1, 1, 1]
    flag[:, 2*w:] = [1, 0, 0]
    return flag


def draw_flag_netherlands(size):
    flag = np.ones((size, size, 3))
    h = size // 3
    flag[:h] = [1, 0, 0]
    flag[h:2*h] = [1, 1, 1]
    flag[2*h:] = [0, 0, 1]
    return flag


def draw_flag_jamaica(size):
    fig, ax = plt.subplots(figsize=(2, 2), dpi=32)
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_aspect('equal')
    ax.axis('off')
    green = '#007847'
    black = '#000000'
    gold = '#FFB915'
    w = size // 4
    ax.add_patch(Polygon([[0, size], [size // 2, size // 2 + w], [size, size]], color=green))
    ax.add_patch(Polygon([[0, 0], [size // 2, size // 2 - w], [size, 0]], color=green))
    ax.add_patch(Polygon([[0, size], [size // 2 - w, size // 2], [0, 0]], color=black))
    ax.add_patch(Polygon([[size, size], [size // 2 + w, size // 2], [size, 0]], color=black))
    ax.add_patch(Polygon([
        [0, 0], [w, 0], [size, size - w], [size, size], [size - w, size], [0, w],
    ], color=gold))
    ax.add_patch(Polygon([
        [0, size], [w, size], [size, w], [size, 0], [size - w, 0], [0, size - w]
    ], color=gold))
    plt.tight_layout()
    canvas = FigureCanvas(fig)
    canvas.draw()
    fig.canvas.print_figure('/tmp/fig.png', bbox_inches='tight', pad_inches=0)
    # Load the image as a numpy array,
    image = Image.open("/tmp/fig.png").convert('RGB')
    image = image.resize((size, size))
    image = np.array(image) / 255
    plt.close()
    return image


def draw_flag_belgium(size):
    flag = np.ones((size, size, 3))
    w = size // 3
    flag[:, :w] = [0, 0, 0]
    flag[:, w:2*w] = [1, 0.843, 0]
    flag[:, 2*w:] = [1, 0, 0]
    return flag


def draw_flag_brazil(size):
    flag = np.ones((size, size, 3))
    flag[:, :] = [0, 0.5, 0]
    cy, cx = size // 2, size // 2
    r = size // 4
    Y, X = np.ogrid[:size, :size]
    mask = (X - cx)**2 + (Y - cy)**2 <= r**2
    # Add yellow rhombus,
    for i in range(size):
        for j in range(size * 4 // 2):
            if abs(i - cy) + abs(j - cx) < size // 2:
                flag[i, j] = [1, 1, 0]
    flag[mask] = [0, 0, 1]  # Blue circle,
    # Covers the lower half of the blue circle,
    mask_white_half = (Y - cy) > 0
    flag[mask & mask_white_half] = [1, 1, 1]
    return flag


def draw_flag_denmark(size):
    flag = np.zeros((size, size, 3))
    flag[:, :] = [1, 0, 0]
    h = size // 5
    w = size // 5
    flag[:, size // 3 - w//2:size // 3 + w//2] = [1, 1, 1]  # Vertical cross,
    flag[size // 2 - h//2:size // 2 + h//2, :] = [1, 1, 1]  # Horizontal cross,
    return flag


def draw_flag_sweden(size):
    flag = np.zeros((size, size, 3))
    flag[:, :] = [0, 0, 1]  # Blue background,
    h = size // 5
    w = size // 5
    flag[:, size // 3 - w//2:size // 3 + w//2] = [1, 1, 0]  # Vertical cross,
    flag[size // 2 - h//2:size // 2 + h//2, :] = [1, 1, 0]  # Horizontal cross,
    return flag


flag_gen_functions = {
    'belgium': draw_flag_belgium,
    'brazil': draw_flag_brazil,
    'denmark': draw_flag_denmark,
    'france': draw_flag_france,
    'germany': draw_flag_germany,
    'jamaica': draw_flag_jamaica,
    'italy': draw_flag_italy,
    'japan': draw_flag_japan,
    'netherlands': draw_flag_netherlands,
    'sweden': draw_flag_sweden,
}
