# Student Performance Analysis

## Team Members
- Arnav Chawla
- Patrick Phung
- Updesh Sachdeva

## Dataset
UCI Student Performance Dataset

Source:
https://archive.ics.uci.edu/dataset/320/student+performance

We will analyze the student-por.csv file, which contains 649 student records and variables related to academic performance, study habits, attendance, family background, and educational support.

## Project Goal
This project examines how study habits, school attendance, and educational support are related to students' final academic performance.

## Running the Analysis Locally

The notebook (`notebooks/Project_Assignment_02.ipynb`) runs in Google Colab.
`src/analysis.py` runs the same analysis from the command line, without Colab,
and saves every table and figure to `results/`.

1. Download `student-por.csv` as described in `data/README.md` and put it in `data/`.
2. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the analysis from the repository root:

   ```bash
   python src/analysis.py
   ```

Output:

- `results/tables/`: summary tables, hypothesis tests, regression and sensitivity results (CSV)
- `results/figures/`: the report figures (PNG), including a chart of the adjusted effects with 95% confidence intervals
- `results/findings.md`: the key numbers for the report and slides

The script also adds a Kruskal–Wallis test across the four study-time groups,
Cohen's d effect sizes, and bootstrap 95% confidence intervals for the
unadjusted group differences. Use `--data` to point to a different file and
`--no-plots` to skip the figures.
