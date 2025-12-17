import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os
import threading

class ImageProcessingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Processing Application")
        self.root.geometry("1400x700")
        self.root.configure(bg="#f5f5f5")

        self.original_image = None
        self.processed_image = None
        self.cap = None
        self.webcam_running = False
        self.current_filter = None

        self.create_gui()

    # ---------------- GUI ---------------- #
    def create_gui(self):
        # Left panel - Controls
        control_frame = tk.Frame(self.root, width=300, bg="#e0e0e0")
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        title_label = tk.Label(control_frame, text="Controls", font=("Helvetica", 16, "bold"), bg="#e0e0e0")
        title_label.pack(pady=15)

        # Buttons style
        button_style = {"font": ("Helvetica", 12), "width": 25, "bg": "#ffffff", "fg": "#333333", "bd": 1, "relief": tk.RAISED}

        # Upload / Reset / Save
        tk.Button(control_frame, text="Upload Image", **button_style, command=self.upload_image).pack(pady=5)
        tk.Button(control_frame, text="Reset Image", **button_style, command=self.reset_image).pack(pady=5)
        tk.Button(control_frame, text="Save Image", **button_style, command=self.save_image).pack(pady=5)

        # Filters section
        filters_label = tk.Label(control_frame, text="Filters", font=("Helvetica", 14, "bold"), bg="#e0e0e0")
        filters_label.pack(pady=10)

        filter_frame = tk.Frame(control_frame, bg="#e0e0e0")
        filter_frame.pack(pady=5)

        tk.Button(filter_frame, text="Grayscale", **button_style, command=lambda: self.apply_filter('grayscale')).pack(pady=3)
        tk.Button(filter_frame, text="Gaussian Blur", **button_style, command=lambda: self.apply_filter('gaussian')).pack(pady=3)
        tk.Button(filter_frame, text="Laplacian Sharpen", **button_style, command=lambda: self.apply_filter('laplacian')).pack(pady=3)
        tk.Button(filter_frame, text="High Pass Filter", **button_style, command=lambda: self.apply_filter('highpass')).pack(pady=3)
        tk.Button(filter_frame, text="Low Pass Filter", **button_style, command=lambda: self.apply_filter('lowpass')).pack(pady=3)
        tk.Button(filter_frame, text="Segmentation", **button_style, command=lambda: self.apply_filter('segmentation')).pack(pady=3)
        tk.Button(filter_frame, text="Histogram Equalization", **button_style, command=lambda: self.apply_filter('hist_eq')).pack(pady=3)
        tk.Button(filter_frame, text="Median Filter", **button_style, command=lambda: self.apply_filter('median')).pack(pady=3)
        tk.Button(filter_frame, text="Salt & Pepper Noise", **button_style, command=lambda: self.apply_filter('saltpepper')).pack(pady=3)

        # Webcam section
        webcam_label = tk.Label(control_frame, text="Webcam", font=("Helvetica", 14, "bold"), bg="#e0e0e0")
        webcam_label.pack(pady=10)

        webcam_frame = tk.Frame(control_frame, bg="#e0e0e0")
        webcam_frame.pack(pady=5)

        tk.Button(webcam_frame, text="Open Webcam", **button_style, command=self.start_webcam).pack(pady=3)
        tk.Button(webcam_frame, text="Stop Webcam", **button_style, command=self.stop_webcam).pack(pady=3)

        # Right panel - Image display
        image_frame = tk.Frame(self.root, bg="#dcdcdc", bd=2, relief=tk.RIDGE)
        image_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=10, pady=10)

        self.original_label = tk.Label(image_frame, text="Original Image", font=("Helvetica", 14), bg="#dcdcdc")
        self.original_label.pack(side=tk.LEFT, padx=20, pady=10)

        self.processed_label = tk.Label(image_frame, text="Processed Image", font=("Helvetica", 14), bg="#dcdcdc")
        self.processed_label.pack(side=tk.RIGHT, padx=20, pady=10)

    # ---------------- Utilities help tkinter  ---------------- #
    def display_image(self, image, label):
        if image is None:
            return
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        image_pil = image_pil.resize((500, 500))
        image_tk = ImageTk.PhotoImage(image_pil)
        label.config(image=image_tk)
        label.image = image_tk

    # ---------------- Image Handling ---------------- #
    def upload_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png *.bmp")])
        if path:
            self.original_image = cv2.imread(path) #read image and covert it to opencv formate and  store the orginal image so it don't chnage on left side
            self.processed_image = self.original_image.copy()  #take copy of original image from left side to right side as processed image 
            self.display_image(self.original_image, self.original_label) #show left side image ..
            self.display_image(self.processed_image, self.processed_label) #show right side image

    def reset_image(self):
        if self.original_image is not None:
            self.processed_image = self.original_image.copy() #change processed image to orginal image
            self.display_image(self.processed_image, self.processed_label)

    # ---------------- Filters ---------------- #
    def apply_filter(self, filter_name):
        if self.processed_image is None:
            return

        self.current_filter = filter_name #remembers which filter is currently selected.
        img = self.processed_image.copy() #do not change original image and make it safe from filter changes

        if filter_name == 'grayscale': #convert image to black and white.
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            self.processed_image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        elif filter_name == 'gaussian': #Makes the image blurred and smooth.
            self.processed_image = cv2.GaussianBlur(img, (5, 5), 0) #(5, 5) → size of the blur effect.

        elif filter_name == 'laplacian': #Detects edges and sharpens the image. (if image color: make it black and white and detect edges), if not colored it sharpens it only 
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) #Converts the color image img into grayscale (black & white).
            lap = cv2.Laplacian(gray, cv2.CV_64F) #find edges using Laplacian operator.
            sharp = gray - lap #Subtracts the Laplacian from the original grayscale image to enhance edges.
            sharp = np.clip(sharp, 0, 255).astype(np.uint8)
            self.processed_image = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR) #Convert back from greyscale to BGR → so GUI can show it.

        elif filter_name == 'highpass':#Keeps high-frequency details (like edges), removes smooth areas.
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # change to greyscale
            blur = cv2.GaussianBlur(gray, (9, 9), 0)#GaussianBlur to blur the image
            high_pass = cv2.subtract(gray, blur)#GaussianBlur to blur the image reomoved it in high_pass
            self.processed_image = cv2.cvtColor(high_pass, cv2.COLOR_GRAY2BGR)#Convert back from greyscale to BGR → so GUI can show it

        elif filter_name == 'lowpass':#Opposite of high-pass: smooths the image, removes edges/noise.
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)# change to greyscale
            low_pass = cv2.GaussianBlur(gray, (9, 9), 0)#GaussianBlur to blur the image keep it in low_pass
            self.processed_image = cv2.cvtColor(low_pass, cv2.COLOR_GRAY2BGR)

        elif filter_name == 'segmentation': #Segment image into object and background using Otsu thresholding
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) #convert image to grayscale
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            self.processed_image = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

        elif filter_name == 'hist_eq':#Enhances contrast by spreading out the most frequent intensity values.
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) #convert image to grayscale
            hist_eq = cv2.equalizeHist(gray) #apply histogram equalization
            self.processed_image = cv2.cvtColor(hist_eq, cv2.COLOR_GRAY2BGR)


        elif filter_name == 'median':#Reduces noise (like salt & pepper) while keeping edges sharp.
            self.processed_image = cv2.medianBlur(img, 5) #5 is the 5×5 surrounding pixels.

        elif filter_name == 'saltpepper':#call function that make salt and pepper (def add_salt_pepper_noise())
            self.processed_image = self.add_salt_pepper_noise(img, 0.02) #0.02 is the amount of noise to add.

        self.display_image(self.processed_image, self.processed_label)

    def add_salt_pepper_noise(self, image, amount=0.02):#Make salt and pepper noise itself. Adds random white and black dots to the image (simulates noisy image).
        output = image.copy()
        total_pixels = image.shape[0] * image.shape[1]
        num_salt = np.ceil(amount * total_pixels * 0.5).astype(int)
        num_pepper = np.ceil(amount * total_pixels * 0.5).astype(int)

        coords = [np.random.randint(0, i - 1, num_salt) for i in image.shape[:2]]
        output[coords[0], coords[1]] = 255

        coords = [np.random.randint(0, i - 1, num_pepper) for i in image.shape[:2]]
        output[coords[0], coords[1]] = 0

        return output

    # ---------------- Save Image ---------------- #
    def save_image(self):
        if self.processed_image is None:
            messagebox.showerror("Error", "No image to save")
            return

        webcam_was_running = self.webcam_running
        if self.webcam_running:
            self.webcam_running = False
            if self.cap:
                self.cap.release()

        image_to_save = np.clip(self.processed_image, 0, 255).astype(np.uint8)

        home_dir = os.path.expanduser("~")
        path = filedialog.asksaveasfilename(
            initialdir=home_dir,
            defaultextension=".png",
            filetypes=[("PNG files", ".png"), ("JPEG files", ".jpg"), ("BMP files", "*.bmp")],
            title="Save Image As"
        )

        if not path:
            if webcam_was_running:
                self.start_webcam()
            return

        try:
            success = cv2.imwrite(path, image_to_save)
            if success:
                messagebox.showinfo("Saved", f"Image saved successfully at:\n{path}")
            else:
                messagebox.showerror("Error", "Failed to save image")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save image:\n{str(e)}")

        if webcam_was_running:
            self.start_webcam()

    # ---------------- Webcam ---------------- #
    def start_webcam(self): #turn on the camera
        if self.webcam_running:
            return
        self.cap = cv2.VideoCapture(0)#Opens the webcam using OpenCV. 0 is usually the default webcam ,
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open webcam")
            return
        self.webcam_running = True
        threading.Thread(target=self.update_webcam, daemon=True).start()#daemon=True → the thread will stop automatically when the app closes.

    def stop_webcam(self): # capture img from webcam and  stop it if i dont need webcam "turn off the camera"
        self.webcam_running = False
        if self.cap:
            self.cap.release()#stop the webcam "turn off camera" so other programs can use it.
        self.original_label.config(image='', text="Original Image")#clears the image display labels and shows text instead.
        self.processed_label.config(image='', text="Processed Image") #clears the image display labels and shows text instead.

    def update_webcam(self):#look at the camera continuously and process the images
        while self.webcam_running:
            ret, frame = self.cap.read()
            if not ret:
                break
            self.original_image = frame.copy()#Stores the frame in both original_image and processed_image.
            self.processed_image = frame.copy()

            if self.current_filter:#If a filter is selected, apply it to the frame in real-time.
                self.apply_filter(self.current_filter)

            self.display_image(self.original_image, self.original_label) #Shows both the original and processed webcam frames on the GUI.
            self.display_image(self.processed_image, self.processed_label)#Shows both the original and processed webcam frames on the GUI.

        if self.cap:
            self.cap.release()#Releases "stop" the webcam "turn off camera" when the loop ends (when self.webcam_running = False).

# ---------------- Run Application ---------------- #
if __name__ == "__main__":#check if file is the main program being run and there is not another file in the same folder by same extension 
    root = tk.Tk() #create main window
    app = ImageProcessingApp(root) #Initialize your app and link it to the window "full class that we put everything in it"
    root.mainloop()#This runs the GUI and waits for user actions "upload,save,reset, webcam" etc. The program keeps running until the user closes the window.