import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
from tensorflow.keras.models import load_model

class DrawingPredictApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Draw a digit")

        self.canvas_width = 200
        self.canvas_height = 200
        self.pen_width = 8

        # Canvas
        self.canvas = tk.Canvas(root, width=self.canvas_width, height=self.canvas_height, bg="white")
        self.canvas.pack()

        self.image = Image.new("L", (self.canvas_width, self.canvas_height), color=255)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.paint)

        # Buttons
        btn_frame = tk.Frame(root)
        btn_frame.pack()

        self.clear_btn = tk.Button(btn_frame, text="Clear", command=self.clear)
        self.clear_btn.pack(side="left")

        self.predict_btn = tk.Button(btn_frame, text="Save & Predict", command=self.save_and_predict)
        self.predict_btn.pack(side="left")

        # Prediction label
        self.pred_label = tk.Label(root, text="Draw a digit and click 'Save & Predict'")
        self.pred_label.pack()

        # Load trained model
        self.model = load_model("mnist_cnn.h5")

    def paint(self, event):
        x1, y1 = (event.x - self.pen_width//2), (event.y - self.pen_width//2)
        x2, y2 = (event.x + self.pen_width//2), (event.y + self.pen_width//2)
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
        self.draw.ellipse([x1, y1, x2, y2], fill=0)

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, self.canvas_width, self.canvas_height], fill=255)
        self.pred_label.config(text="Draw a digit and click 'Save & Predict'")

    def save_and_predict(self):
        # Resize and invert to match MNIST
        img = self.image.resize((28,28))
        img = ImageOps.invert(img)
        img_array = np.array(img).astype("float32") / 255.0
        img_array = img_array.reshape(1,28,28,1)

        # Predict
        pred = self.model.predict(img_array)
        digit = np.argmax(pred)
        self.pred_label.config(text=f"Predicted digit: {digit}")

        # Optionally save to view how it looks after transformation
        img.save("digit.png")

if __name__ == "__main__":
    root = tk.Tk()
    app = DrawingPredictApp(root)
    root.mainloop()
