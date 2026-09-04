"""InternVL dynamic tiling — extracted from the validated v1 evaluator
(tools/eval_internvl.py) so the v2 wrapper reuses the exact preprocessing
that reproduced published numbers."""
import torch


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size=448):
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB")),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def find_closest_ratio(ar, ratios, w, h, sz):
    best, bd = (1, 1), float("inf")
    for r in ratios:
        tar = r[0] / r[1]
        d = abs(ar - tar)
        if d < bd:
            bd, best = d, r
    return best


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448):
    w, h = image.size
    ar = w / h
    ratios = sorted({(i, j) for n in range(min_num, max_num + 1)
                     for i in range(1, n + 1) for j in range(1, n + 1)
                     if min_num <= i * j <= max_num}, key=lambda x: x[0] * x[1])
    rb = find_closest_ratio(ar, ratios, w, h, image_size)
    tw, th = image_size * rb[0], image_size * rb[1]
    blocks = rb[0] * rb[1]
    resized = image.resize((tw, th))
    imgs = []
    cols = tw // image_size
    for i in range(blocks):
        box = ((i % cols) * image_size, (i // cols) * image_size,
               ((i % cols) + 1) * image_size, ((i // cols) + 1) * image_size)
        imgs.append(resized.crop(box))
    if len(imgs) != 1:
        imgs.append(image.resize((image_size, image_size)))
    return imgs


def load_image_tiles(image, input_size=448, max_num=12):
    import torch
    tf = build_transform(input_size)
    imgs = dynamic_preprocess(image.convert("RGB"), max_num=max_num, image_size=input_size)
    return torch.stack([tf(im) for im in imgs])


