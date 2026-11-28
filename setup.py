from setuptools import setup, find_packages

setup(
    name="kavach-vision",
    version="2.0.0",
    description="KAVACH-VISION: trustworthy computer-vision integrity assurance for data, models and inference outputs",
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.10",
    entry_points={"console_scripts": ["kavach=kavach.cli:main"]},
    include_package_data=True,
    package_data={"kavach": ["reports/templates/*.html", "dashboard/static/css/*.css", "dashboard/static/img/*"]},
)
