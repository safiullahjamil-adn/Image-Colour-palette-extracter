import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.cluster import KMeans


class PaletteExtractor:

    def __init__(self, image):
        # make the image RGB and small, so the program is fast
        image = image.convert("RGB")
        image = image.resize((100, 100))
        # turn the image into a list of pixels: each row is R, G, B
        self.pixels = np.array(image).reshape(-1, 3)

    def to_hex(self, color):
        r = int(color[0])
        g = int(color[1])
        b = int(color[2])
        return "#%02X%02X%02X" % (r, g, b)

    def get_colors(self, number):
        # an image can have less than the chosen number of colors
        different = len(np.unique(self.pixels, axis=0))
        k = min(number, different)

        # K-Means puts similar pixels into k groups
        model = KMeans(n_clusters=k, n_init=10, random_state=1)
        model.fit(self.pixels)

        # count how many pixels are in each group (biggest first)
        counts = pd.Series(model.labels_).value_counts()

        results = []
        for group in counts.index:
            color = model.cluster_centers_[group].round()
            percent = counts[group] / len(self.pixels) * 100
            results.append((self.to_hex(color), percent))
        return results

    def simple_count(self):
        # baseline: the 5 exact colors that appear most often
        table = pd.DataFrame(self.pixels, columns=["R", "G", "B"])
        return table.value_counts().head(5)


# light background colour
st.markdown("<style>.stApp {background-color: #EEF2FF;}</style>", unsafe_allow_html=True)

st.title(":rainbow[Image Color Palette Extractor]")

number = st.slider("How many colors?", 2, 8, 5)
file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if file is not None:
    image = Image.open(file)
    st.image(image)

    extractor = PaletteExtractor(image)
    results = extractor.get_colors(number)

    st.subheader(":violet[Dominant colors]", divider="rainbow")
    hex_codes = []
    percents = []
    columns = st.columns(len(results))  # colors side by side
    for column, (hex_code, percent) in zip(columns, results):
        hex_codes.append(hex_code)
        percents.append(percent)
        # draw a colored box (swatch)
        swatch = Image.new("RGB", (100, 100), hex_code)
        column.image(swatch)
        column.write(hex_code)
        column.write(str(round(percent, 1)) + " %")

    st.success("🏆 Top color: " + hex_codes[0])
    st.balloons()

    st.subheader(":violet[Chart]", divider="rainbow")
    figure, ax = plt.subplots()
    ax.bar(hex_codes, percents, color=hex_codes, edgecolor="black")
    ax.set_ylabel("Percentage")
    st.pyplot(figure)

    st.subheader(":violet[Copy palette]", divider="rainbow")
    st.code(", ".join(hex_codes))
    st.download_button("Download palette", ", ".join(hex_codes), "palette.txt")

    st.subheader(":violet[Baseline (simple value_counts)]", divider="rainbow")
    st.write("This counts only exactly matching colors. K-Means groups similar colors.")
    st.write(extractor.simple_count())