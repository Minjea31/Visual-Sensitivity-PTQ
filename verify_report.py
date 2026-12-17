from html.parser import HTMLParser
import base64
from pathlib import Path
from io import BytesIO
from PIL import Image


class Report(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = 0
        self.tables = 0

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            data = dict(attrs)["src"]
            assert data.startswith("data:image/")
            with Image.open(
                BytesIO(base64.b64decode(data.split(",")[1], validate=True))
            ) as image:
                image.verify()
            self.images += 1
        if tag == "table":
            self.tables += 1


html = Path("report.html").read_text()
report = Report()
report.feed(html)
report.close()
assert report.images >= 6 and report.tables >= 6
assert "POPE 보정값이 VQAv2에서도" in html
print(report.images, "embedded images verified", report.tables, "tables")
