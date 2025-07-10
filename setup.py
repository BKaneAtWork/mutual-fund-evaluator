from setuptools import setup, find_packages

setup(
    name="ai-east-strat",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "flask",
        "werkzeug",
        "PyPDF2",
        "python-docx",
        "python-dotenv",
        "numpy",
        "pandas",
        "torch",
        "transformers",
        "sentence-transformers",
        "openai",
        "couchbase",
    ],
    author="",
    author_email="",
    description="AI-based strategy project with Couchbase and OpenAI integration",
    include_package_data=True,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.8',
)
