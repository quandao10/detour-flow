"""Fixed probe prompts for the in-training preview (--preview_probe): one image per prompt with a fixed seed,
so every preview shows the same pictures and iterations compare directly. Covers what GenEval / DPG and a viewer check:
faces and people, hands, counting, colour binding, position, text rendering, styles, dense multi-object prompts, and
non-square shapes (the stage B aspect buckets). Entries: (label, prompt, (H, W) or None for the square training size)."""

PROBE = [
    # people and faces
    ('face: elderly', 'A close-up portrait photo of an elderly woman with deep wrinkles and silver hair, soft window light, 85mm lens.', None),
    ('face: young man', 'A smiling young man with curly black hair and freckles, wearing a yellow raincoat in light rain, portrait photo.', None),
    ('group', 'Three friends laughing around a campfire at night, their faces lit by the warm glow, candid photo.', None),
    ('hands', 'Close-up of two hands holding a steaming cup of coffee, knitted sweater sleeves, morning light.', None),
    # counting
    ('count: 5 ducks', 'Five yellow rubber ducks in a row on the edge of a white bathtub.', None),
    ('count: 3 cats', 'a photo of three cats', None),
    ('count + colour', 'Two black dogs and one white dog running on a sandy beach.', None),
    # colour binding and position
    ('colour binding', 'A blue car parked next to a red bicycle in front of a yellow wall.', None),
    ('colour: geneval', 'a photo of a purple umbrella and a green suitcase', None),
    ('position: left of', 'a photo of a dog left of a cat', None),
    ('position: on top', 'A ceramic mug on top of a stack of three old books on a wooden desk.', None),
    # text
    ('text: neon', 'A neon sign on a brick wall that reads "OPEN 24 HOURS".', None),
    ('text: poster', 'A vintage travel poster with the title "THE GREAT ESCAPE" in bold letters above a hot air balloon.', None),
    ('text: handwriting', 'A white coffee cup with the word "Monday" written on it in black handwriting.', None),
    # styles
    ('style: anime', 'An anime illustration of a girl with short blue hair standing on a rooftop at sunset, cel shading.', None),
    ('style: oil painting', 'An impressionist oil painting of a fishing harbour at dawn, thick visible brush strokes.', None),
    ('style: pixel art', 'A pixel art scene of a knight fighting a dragon in front of a castle, 16-bit video game style.', None),
    ('style: 3D render', 'A 3D render of a cute robot made of glossy orange plastic, studio lighting, isometric view.', None),
    ('style: watercolor', 'A loose watercolor painting of a fox curled up asleep in autumn leaves.', None),
    ('style: line art', 'A black ink line drawing of a cat sitting on a stack of books, minimal, white background.', None),
    # scenes and detail
    ('macro', 'A macro photograph of a honeybee on a lavender flower, sharp focus, shallow depth of field.', None),
    ('food', 'A bowl of ramen with a soft-boiled egg, sliced pork, green onions and nori, top-down view.', None),
    ('surreal', 'An astronaut riding a horse on the surface of the moon, Earth rising in the black sky, photorealistic.', None),
    ('dense (DPG)', 'A bustling night market in Taipei: rows of food stalls under red paper lanterns, a vendor in a white apron '
                    'grilling skewers over charcoal, steam rising, customers holding paper bowls, a blue neon sign in the '
                    'background and wet pavement reflecting the lights.', None),
    # non-square (aspect buckets): (H, W)
    ('landscape 608x416', 'A panoramic photo of a city skyline at golden hour with a river in the foreground.', (416, 608)),
    ('banner 704x352', 'A wide banner with the text "SUMMER SALE" in big white letters over a turquoise ocean.', (352, 704)),
    ('portrait 416x608', 'A full-body fashion photo of a woman in a red coat walking down a snowy street.', (608, 416)),
    ('portrait 352x704', 'A tall lighthouse on a rocky cliff under a starry night sky.', (704, 352)),
]

# Extended probes (--preview_probe_ext): one per kind of image a general T2I model should handle.
# One or two per coverage dimension the base list misses: hands, crowds, comic / chibi / flat vector, camera angles,
# materials, lighting, UI / infographic / logo design, non-Latin text, landmarks, eras and cultures, imagination.
PROBE_EXT = [
    ('hands: piano', 'Close-up of a pianist\'s two hands playing the keys of a grand piano, all ten fingers clearly visible, soft stage light.', None),
    ('hands: counting', 'A child holding up three fingers on one hand and two fingers on the other, plain white background, photo.', None),
    ('crowd', 'A crowded street festival with dozens of people dancing under strings of lanterns, wide-angle photo at dusk.', None),
    ('comic panel', 'A four-panel comic strip of a cat trying to catch a red laser dot, bold ink outlines and flat colors.', None),
    ('chibi', 'A chibi anime character with big sparkling eyes eating a giant strawberry, pastel colors, white background.', None),
    ('flat vector', 'A flat vector illustration of a mountain lake with a canoe, minimal geometric shapes, limited color palette.', None),
    ('aerial', 'An aerial drone photo looking straight down at a winding river through autumn forest.', None),
    ('low angle', 'A low-angle photo looking up at a towering lighthouse against storm clouds.', None),
    ('materials', 'A still life of a glass bottle, a brushed copper kettle, a velvet cushion and a marble egg on a wooden table, studio lighting.', None),
    ('lighting: neon rain', 'A woman with an umbrella on a rainy street at night, lit by pink and blue neon signs reflecting in the puddles.', None),
    ('lighting: candle', 'A medieval monk reading a book by candlelight in a stone room, chiaroscuro painting.', None),
    ('UI mockup', 'A clean mobile app screen for a weather app showing "72°F" and "Sunny" with a sun icon, flat UI design.', None),
    ('infographic', 'A simple infographic with three steps labelled "Plan", "Build" and "Launch", each with an icon and an arrow.', None),
    ('logo', 'A minimalist logo of a fox head made of orange triangles above the word "FOXLAB" on a white background.', None),
    ('chinese text', 'A red Chinese New Year poster with the characters "福" and "新年快乐" in gold calligraphy.', None),
    ('landmark', 'The Eiffel Tower at sunrise seen from the Trocadero, a few tourists in the foreground, photo.', None),
    ('era / culture', 'A 1920s jazz band playing in a smoky speakeasy, black and white vintage photograph.', None),
    ('culture: kimono', 'A woman in a traditional kimono walking past red torii gates in Kyoto, soft morning light.', None),
    ('imagination', 'A whale swimming through clouds above a city, its body made of stained glass, surreal digital art.', None),
]


def probe_for(img_size, extended=False):
    """The probe list for a training size. Non-square shapes are given at 512; at other sizes they are scaled to the
    same pixel count as img_size^2 (multiples of 32), at sizes below 512 they are dropped. extended adds PROBE_EXT."""
    out = []
    for lab, p, hw in PROBE + (PROBE_EXT if extended else []):
        if hw is None:
            out.append((lab, p, None))
        elif img_size == 512:
            out.append((lab, p, hw))
        elif img_size > 512:
            k = img_size / 512
            out.append((lab.split(' ')[0] + ' {}x{}'.format(int(round(hw[1] * k / 32)) * 32, int(round(hw[0] * k / 32)) * 32), p,
                        (int(round(hw[0] * k / 32)) * 32, int(round(hw[1] * k / 32)) * 32)))
    return out
