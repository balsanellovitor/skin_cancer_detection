import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # acha config.py
from config import FRIEDMAN_DIR
from PIL import Image, ImageDraw, ImageFont

def merge_critical_difference_diagrams(
    image_paths,
    n_cols=4,
    output_path="cd_diagrams_merged.png",
    dpi=300,
    padding=30,
    label_height=40,
    bg_color=(255, 255, 255)
):
    """
    Junta múltiplos diagramas de diferença crítica em uma única imagem
    com legendas automáticas (Task 1, Task 2, ...).
    """

    images = [Image.open(p).convert("RGB") for p in image_paths]

    # Normaliza alturas
    max_height = max(img.height for img in images)
    resized_images = []

    for img in images:
        scale = max_height / img.height
        new_width = int(img.width * scale)
        resized_images.append(img.resize((new_width, max_height), Image.LANCZOS))

    n_rows = (len(resized_images) + n_cols - 1) // n_cols

    row_widths = []
    for r in range(n_rows):
        row_imgs = resized_images[r * n_cols:(r + 1) * n_cols]
        row_widths.append(
            sum(img.width for img in row_imgs)
            + padding * (len(row_imgs) - 1)
        )

    final_width = max(row_widths) + 2 * padding
    final_height = (
        n_rows * (max_height + label_height)
        + (n_rows - 1) * padding
        + 2 * padding
    )

    final_img = Image.new("RGB", (final_width, final_height), bg_color)
    draw = ImageDraw.Draw(final_img)

    # Fonte (fallback automático)
    try:
        font = ImageFont.truetype(
        r"C:/Windows/Fonts/times.ttf",
        22
    )
    except:
        font = ImageFont.load_default()

    y_offset = padding
    img_idx = 0

    for r in range(n_rows):
        x_offset = padding
        for img in resized_images[r * n_cols:(r + 1) * n_cols]:

            # Cola a imagem
            final_img.paste(img, (x_offset, y_offset))

            # Texto da legenda
            label = f"Task {img_idx + 1}"
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_width = text_bbox[2] - text_bbox[0]

            text_x = x_offset + (img.width - text_width) // 2
            text_y = y_offset + img.height + 5

            draw.text((text_x, text_y), label, fill=(0, 0, 0), font=font)

            x_offset += img.width + padding
            img_idx += 1

        y_offset += max_height + label_height + padding

    final_img.save(output_path, dpi=(dpi, dpi))
    print(f"Imagem final salva em: {output_path} (DPI={dpi})")


# ==========================
# EXEMPLO DE USO
# ==========================
if __name__ == "__main__":
    image_list = [
        str(FRIEDMAN_DIR / "diagrama_cd_tarefa_1.png"),
        str(FRIEDMAN_DIR / "diagrama_cd_tarefa_2.png"),
        str(FRIEDMAN_DIR / "diagrama_cd_tarefa_3.png"),
        str(FRIEDMAN_DIR / "diagrama_cd_tarefa_4.png"),

    ]

    merge_critical_difference_diagrams(
        image_paths=image_list,
        n_cols=2,
        output_path=str(FRIEDMAN_DIR / "diagrama_cd_tarefas_1_4.png"),
        dpi=300
    )
