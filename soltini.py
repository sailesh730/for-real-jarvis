
import tkinter as tk
import math
import random
import time

# ================= SETTINGS =================
WIDTH, HEIGHT = 1100, 650
DURATION = 12
FPS = 30

root = tk.Tk()
root.title("MY SOLTINI ❤️")
root.geometry(f"{WIDTH}x{HEIGHT}")
root.configure(bg="#080014")
root.resizable(False, False)

canvas = tk.Canvas(
    root, width=WIDTH, height=HEIGHT,
    bg="#080014", highlightthickness=0
)
canvas.pack()

start_time = time.time()
particles = []

# Create background particles
for _ in range(100):
    particles.append({
        "x": random.randint(0, WIDTH),
        "y": random.randint(0, HEIGHT),
        "speed": random.uniform(0.5, 2),
        "size": random.randint(1, 3),
        "phase": random.random() * 6
    })


def ease(t):
    return 1 - (1 - t) ** 3


def draw_background(t):
    canvas.delete("background")

    # Animated glowing circles
    for i in range(8):
        x = WIDTH / 2 + math.sin(t * 0.5 + i) * 400
        y = HEIGHT / 2 + math.cos(t * 0.4 + i) * 250
        r = 100 + 25 * math.sin(t + i)

        canvas.create_oval(
            x-r, y-r, x+r, y+r,
            outline="#35105c",
            width=2,
            tags="background"
        )

    # Floating stars
    for p in particles:
        p["y"] -= p["speed"]

        if p["y"] < 0:
            p["y"] = HEIGHT
            p["x"] = random.randint(0, WIDTH)

        x = p["x"]
        y = p["y"]
        s = p["size"]

        canvas.create_oval(
            x-s, y-s, x+s, y+s,
            fill="#d9b5ff",
            outline="",
            tags="background"
        )


def glowing_text(text, x, y, size, color, font="Arial"):
    # Glow layers
    for offset, glow in [
        (12, "#301044"),
        (7, "#632080"),
        (3, "#a34ccc")
    ]:
        canvas.create_text(
            x, y,
            text=text,
            font=(font, size, "bold"),
            fill=glow,
            tags="animation"
        )

    canvas.create_text(
        x, y,
        text=text,
        font=(font, size, "bold"),
        fill=color,
        tags="animation"
    )


def animate():
    elapsed = time.time() - start_time

    if elapsed >= DURATION:
        canvas.delete("all")
        glowing_text(
            "MY SOLTINI ❤️",
            WIDTH // 2,
            HEIGHT // 2,
            62,
            "#ffd700"
        )
        canvas.create_text(
            WIDTH // 2, HEIGHT // 2 + 100,
            text="FOREVER SPECIAL ✨",
            font=("Arial", 22, "bold"),
            fill="#ffb6e6"
        )
        return

    canvas.delete("all")
    draw_background(elapsed)

    # Scene 1: ANSHU
    if elapsed < 3.5:
        p = ease(min(elapsed / 1.5, 1))
        size = int(15 + 55 * p)

        glowing_text(
            "ANSHU",
            WIDTH // 2,
            HEIGHT // 2,
            size,
            "#ffffff"
        )

        canvas.create_text(
            WIDTH // 2,
            HEIGHT // 2 + 90,
            text="✨ A SPECIAL NAME ✨",
            font=("Arial", 18, "bold"),
            fill="#d7aaff"
        )

    # Scene 2: NO NO
    elif elapsed < 6.5:
        p = elapsed - 3.5

        glowing_text(
            "NO NO...",
            WIDTH // 2,
            HEIGHT // 2,
            int(45 + 10 * math.sin(p * 5)),
            "#ff66cc"
        )

        canvas.create_text(
            WIDTH // 2,
            HEIGHT // 2 + 90,
            text="WAIT FOR IT...",
            font=("Arial", 19, "bold"),
            fill="#ffffff"
        )

    # Scene 3: MY SOLTINI
    else:
        p = elapsed - 6.5
        pulse = math.sin(p * 4)

        size = int(42 + 12 * (1 + pulse) / 2)

        # Rotating decorative stars
        for i in range(12):
            angle = p * 0.8 + i * math.pi / 6
            radius = 220 + 15 * math.sin(p * 3)

            x = WIDTH / 2 + math.cos(angle) * radius
            y = HEIGHT / 2 + math.sin(angle) * radius

            canvas.create_text(
                x, y,
                text="✦",
                font=("Arial", 20),
                fill="#ffd700"
            )

        glowing_text(
            "MY SOLTINI",
            WIDTH // 2,
            HEIGHT // 2 - 20,
            size,
            "#ffe28a"
        )

        canvas.create_text(
            WIDTH // 2,
            HEIGHT // 2 + 75,
            text="❤️ ✨ YOU ARE SPECIAL ✨ ❤️",
            font=("Arial", 19, "bold"),
            fill="#ff8acb"
        )

    root.after(int(1000 / FPS), animate)


animate()
root.mainloop()
