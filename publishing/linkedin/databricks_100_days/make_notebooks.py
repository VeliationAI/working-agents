"""Create the first beginner notebooks for the 100-day Databricks challenge."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def save(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    path = HERE / name
    nbf.write(nb, path)
    print(path)


def day_01() -> None:
    save(
        "day_01_what_is_data_engineering.ipynb",
        [
            md(
                """
# Day 1 of 100: What is data engineering?

**100 Days of Data Engineering with Databricks**

This lesson is written for beginners, including Class 10 students.

## The idea

A school keeps records: student names, attendance, marks, and fees. These records are **data**.

**Data engineering** is the work of:

1. Collecting data
2. Cleaning data
3. Organizing data
4. Delivering data so other people can use it

Think of the school office. Teachers send attendance sheets from different classes. Someone checks for missing names, puts the sheets into one register, and gives the principal the total number of students present. That work is similar to data engineering.

## What is Databricks?

**Databricks** is a platform where teams store data and run code on it. Many people can work with the same data there.

In this challenge, we start with small Python examples that run on a normal computer. Later lessons use Databricks and Spark.
"""
            ),
            md(
                """
## Practical example: attendance

Five students from Class 10A have an attendance record for Monday.

`True` means the student was present. `False` means the student was absent.
"""
            ),
            code(
                """
attendance = [
    {"student": "Asha", "class_name": "10A", "present": True},
    {"student": "Ravi", "class_name": "10A", "present": True},
    {"student": "Meera", "class_name": "10A", "present": False},
    {"student": "Kiran", "class_name": "10A", "present": True},
    {"student": "Zoya", "class_name": "10A", "present": False},
]

for record in attendance:
    status = "Present" if record["present"] else "Absent"
    print(record["student"], "-", status)
"""
            ),
            md(
                """
## Count the students

A principal may ask: how many students were present?

The code below counts the records where `present` is `True`.
"""
            ),
            code(
                """
total_students = len(attendance)
present_students = sum(1 for record in attendance if record["present"])
absent_students = total_students - present_students

print("Total students:", total_students)
print("Present:", present_students)
print("Absent:", absent_students)
"""
            ),
            md(
                """
## Put the records in a table

A table makes the records easier to read. Each student is one **row**. Each detail, such as the name, is one **column**.
"""
            ),
            code(
                """
import pandas as pd

attendance_table = pd.DataFrame(attendance)
attendance_table
"""
            ),
            md(
                """
## The same idea in Databricks

Databricks uses Spark to work with tables. The code below is the Databricks version of the table above. Run it in a Databricks notebook, where `spark` is available.

```python
attendance_spark = spark.createDataFrame(attendance_table)
attendance_spark.show()

present_count = attendance_spark.filter(attendance_spark.present == True).count()
print("Present:", present_count)
```

## What you learned

- Data is a collection of records.
- Data engineering collects, cleans, organizes, and delivers data.
- A table stores records in rows and columns.
- Databricks is a platform for storing data and running code on it.

## Practice

Add one more student, `"Dev"`, who was present. Run the notebook again. The total should become 6, and the number present should become 4.
"""
            ),
            md(
                """
## LinkedIn post

Day 1 of 100: Data Engineering with Databricks

Today I started with one question: what does a data engineer do?

A school keeps attendance, marks, and fees. Those records are data.

A data engineer collects the data, cleans it, organizes it, and delivers it so other people can use it.

In the notebook, I used a small attendance list for Class 10A:

- 5 students
- 3 present
- 2 absent

I put the records into a table with rows and columns.

Databricks is a platform where teams store data and run code on it. I will build toward it step by step, starting from the basics.

If you are learning data engineering, follow along. Tomorrow: tables, rows, and columns.

#100DaysOfDataEngineering #Databricks #DataEngineering #Python #LearnInPublic
"""
            ),
        ],
    )


def day_02() -> None:
    save(
        "day_02_tables_rows_columns.ipynb",
        [
            md(
                """
# Day 2 of 100: Tables, rows, and columns

**100 Days of Data Engineering with Databricks**

## The idea

A **table** stores data in a grid, like a page in a school register.

- A **row** is one record. In a marks table, one row is one student.
- A **column** is one kind of detail. Name, subject, and marks are columns.
- A **cell** is one value where a row and a column meet.
"""
            ),
            code(
                """
import pandas as pd

marks = pd.DataFrame(
    [
        {"student": "Asha", "subject": "Maths", "marks": 88},
        {"student": "Ravi", "subject": "Maths", "marks": 74},
        {"student": "Meera", "subject": "Maths", "marks": 91},
        {"student": "Kiran", "subject": "Maths", "marks": 65},
    ]
)

marks
"""
            ),
            md(
                """
## Count rows and columns

`shape` tells us how many rows and columns the table has.
"""
            ),
            code(
                """
rows, columns = marks.shape
print("Rows:", rows)
print("Columns:", columns)
print("Column names:", list(marks.columns))
"""
            ),
            md("## Look at one column\n\nChoose the column name inside square brackets."),
            code(
                """
print(marks["student"])
print()
print(marks["marks"])
"""
            ),
            md("## Look at one row\n\nRow numbers start at 0. Row 0 is the first student."),
            code(
                """
print(marks.loc[0])
"""
            ),
            md(
                """
## The same idea in Databricks

```python
marks_spark = spark.createDataFrame(marks)
marks_spark.show()

print("Rows:", marks_spark.count())
print("Columns:", marks_spark.columns)

marks_spark.select("student", "marks").show()
```

## What you learned

- A table has rows and columns.
- One row holds one record.
- One column holds one kind of detail.

## Practice

Add a column called `grade`. Give Asha, Ravi, Meera, and Kiran the grades A, B, A, and C. Print the table again.
"""
            ),
            md(
                """
## LinkedIn post

Day 2 of 100: Data Engineering with Databricks

Today's topic: tables, rows, and columns.

A table is like a page in a school register.

- One row is one record, such as one student.
- One column is one kind of detail, such as marks.
- One cell is a single value.

My practice table has 4 students and 3 columns: student, subject, and marks.

In Databricks, the same table can be stored as a Spark DataFrame and displayed with show().

Tomorrow: reading a CSV file.

#100DaysOfDataEngineering #Databricks #DataEngineering #Python #LearnInPublic
"""
            ),
        ],
    )


def day_03() -> None:
    save(
        "day_03_read_a_csv_file.ipynb",
        [
            md(
                """
# Day 3 of 100: Read a CSV file

**100 Days of Data Engineering with Databricks**

## The idea

A **CSV** file stores a table as text. CSV means **comma-separated values**.

The first line usually contains the column names. Each next line is one row. Commas separate the values.

```text
student,subject,marks
Asha,Maths,88
Ravi,Maths,74
```

Data engineers often receive data as CSV files, so reading one is a basic skill.
"""
            ),
            md("## Create a small CSV file\n\nThis writes a file named `marks.csv` in the notebook folder."),
            code(
                """
from pathlib import Path

csv_text = \"\"\"student,subject,marks
Asha,Maths,88
Ravi,Maths,74
Meera,Maths,91
Kiran,Maths,65
\"\"\"

csv_path = Path("marks.csv")
csv_path.write_text(csv_text, encoding="utf-8")

print(csv_path.read_text(encoding="utf-8"))
"""
            ),
            md("## Read the CSV file into a table"),
            code(
                """
import pandas as pd

marks = pd.read_csv("marks.csv")
marks
"""
            ),
            md("## Check what was loaded"),
            code(
                """
print("Rows:", len(marks))
print("Columns:", list(marks.columns))
print("Average marks:", marks["marks"].mean())
print("Highest marks:", marks["marks"].max())
"""
            ),
            md(
                """
## The same idea in Databricks

Upload `marks.csv` to a location Databricks can read, then use that path.

```python
marks_spark = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("/path/to/marks.csv")
)

marks_spark.show()
marks_spark.printSchema()
```

`header=True` means the first line contains column names. `inferSchema=True` asks Spark to detect whether a column contains numbers or text.

## What you learned

- A CSV file stores table data as text.
- The first line can contain column names.
- pandas reads a CSV file with `pd.read_csv()`.
- Databricks reads a CSV file with `spark.read.csv()`.

## Practice

Add this line to the CSV text: `Zoya,Maths,80`. Run the notebook again and check that the table has 5 rows.
"""
            ),
            md(
                """
## LinkedIn post

Day 3 of 100: Data Engineering with Databricks

Today's topic: reading a CSV file.

A CSV file stores a table as text. Commas separate the values, and each line is usually one row.

I created a small marks file for four students and read it into a table.

The result:

- 4 rows
- 3 columns: student, subject, marks
- Average marks: 79.5
- Highest marks: 91

In Databricks, Spark reads the same kind of file with spark.read.csv().

Tomorrow: finding missing values.

#100DaysOfDataEngineering #Databricks #DataEngineering #Python #LearnInPublic
"""
            ),
        ],
    )


def day_04() -> None:
    save(
        "day_04_find_missing_values.ipynb",
        [
            md(
                """
# Day 4 of 100: Find missing values

**100 Days of Data Engineering with Databricks**

## The idea

Sometimes a value is missing. A student may have no marks entered, or a name may be blank.

A missing value is an empty place in the table. In pandas, it often appears as `NaN`.

Before using data, check where values are missing.
"""
            ),
            code(
                """
import pandas as pd
import numpy as np

marks = pd.DataFrame(
    {
        "student": ["Asha", "Ravi", "Meera", "Kiran", None],
        "subject": ["Maths", "Maths", "Maths", "Maths", "Maths"],
        "marks": [88, 74, np.nan, 65, 80],
    }
)

marks
"""
            ),
            md("## Find the missing values\n\n`True` means the value is missing."),
            code(
                """
marks.isna()
"""
            ),
            md("## Count missing values in each column"),
            code(
                """
missing_by_column = marks.isna().sum()
print(missing_by_column)
"""
            ),
            md("## Show the rows that have a missing value"),
            code(
                """
rows_with_missing = marks[marks.isna().any(axis=1)]
rows_with_missing
"""
            ),
            md(
                """
## The same idea in Databricks

```python
from pyspark.sql import functions as F

marks_spark = spark.createDataFrame(marks)

marks_spark.select([
    F.sum(F.col(column).isNull().cast("int")).alias(column)
    for column in marks_spark.columns
]).show()
```

In Spark, a missing value is called `null`.

## What you learned

- A missing value is an empty place in the data.
- `isna()` finds missing values in pandas.
- Count missing values before deciding how to handle them.

## Practice

Add a missing mark for Kiran. Count the missing values again. The marks column should have 2 missing values.
"""
            ),
            md(
                """
## LinkedIn post

Day 4 of 100: Data Engineering with Databricks

Today's topic: missing values.

Real data sometimes has empty places. A mark may not be entered. A name may be blank.

I checked a small marks table and found:

- 1 missing student name
- 1 missing mark

Finding missing values comes before cleaning them. If we skip this check, a later total or average can be misleading.

In Spark on Databricks, a missing value is called null, and isNull() helps find it.

Tomorrow: removing duplicate rows.

#100DaysOfDataEngineering #Databricks #DataEngineering #DataQuality #LearnInPublic
"""
            ),
        ],
    )


def day_05() -> None:
    save(
        "day_05_remove_duplicate_rows.ipynb",
        [
            md(
                """
# Day 5 of 100: Remove duplicate rows

**100 Days of Data Engineering with Databricks**

## The idea

A **duplicate** is a record that appears more than once.

If the same student's marks are entered twice, a count can become too high. Find duplicate rows before using the data.
"""
            ),
            code(
                """
import pandas as pd

marks = pd.DataFrame(
    [
        {"student": "Asha", "subject": "Maths", "marks": 88},
        {"student": "Ravi", "subject": "Maths", "marks": 74},
        {"student": "Asha", "subject": "Maths", "marks": 88},
        {"student": "Meera", "subject": "Maths", "marks": 91},
        {"student": "Ravi", "subject": "Maths", "marks": 74},
    ]
)

marks
"""
            ),
            md("## Find duplicate rows\n\n`True` means this row is a repeat of an earlier row."),
            code(
                """
print(marks.duplicated())
print()
print("Duplicate rows:", marks.duplicated().sum())
"""
            ),
            md("## Show the repeated rows"),
            code(
                """
marks[marks.duplicated(keep=False)]
"""
            ),
            md("## Keep one copy of each row"),
            code(
                """
clean_marks = marks.drop_duplicates().reset_index(drop=True)

print("Rows before:", len(marks))
print("Rows after:", len(clean_marks))
clean_marks
"""
            ),
            md(
                """
## The same idea in Databricks

```python
marks_spark = spark.createDataFrame(marks)
clean_spark = marks_spark.dropDuplicates()

print("Rows before:", marks_spark.count())
print("Rows after:", clean_spark.count())
clean_spark.show()
```

## What you learned

- A duplicate is a repeated record.
- Duplicate rows can make counts wrong.
- `drop_duplicates()` keeps one copy of each repeated row.

## Practice

Add another copy of Meera's row. Check how many duplicate rows the table has, then remove them.
"""
            ),
            md(
                """
## LinkedIn post

Day 5 of 100: Data Engineering with Databricks

Today's topic: duplicate rows.

A duplicate is a record that appears more than once. If a student's marks are entered twice, totals and counts can be wrong.

My practice table started with 5 rows. Two of them were repeats:

- Asha's marks appeared twice
- Ravi's marks appeared twice

After keeping one copy of each row, the table had 3 rows.

In Databricks, Spark removes repeated rows with dropDuplicates().

Tomorrow: choosing and renaming columns.

#100DaysOfDataEngineering #Databricks #DataEngineering #DataQuality #LearnInPublic
"""
            ),
        ],
    )


def day_06() -> None:
    save(
        "day_06_choose_and_rename_columns.ipynb",
        [
            md(
                """
# Day 6 of 100: Choose and rename columns

**100 Days of Data Engineering with Databricks**

## The idea

A source file can contain columns you do not need. Column names can also be unclear.

Two useful cleaning steps are:

1. Keep the columns needed for the task.
2. Give columns clear names.
"""
            ),
            code(
                """
import pandas as pd

students = pd.DataFrame(
    {
        "stu_id": [101, 102, 103, 104],
        "stu_nm": ["Asha", "Ravi", "Meera", "Kiran"],
        "cls": ["10A", "10A", "10B", "10B"],
        "mks": [88, 74, 91, 65],
        "internal_note": ["ok", "ok", "check", "ok"],
    }
)

students
"""
            ),
            md("## Keep the columns needed for a marks report"),
            code(
                """
selected = students[["stu_id", "stu_nm", "cls", "mks"]]
selected
"""
            ),
            md("## Rename the columns so they are easy to understand"),
            code(
                """
renamed = selected.rename(
    columns={
        "stu_id": "student_id",
        "stu_nm": "student_name",
        "cls": "class_name",
        "mks": "marks",
    }
)

renamed
"""
            ),
            md(
                """
## The same idea in Databricks

```python
students_spark = spark.createDataFrame(students)

renamed_spark = (
    students_spark
    .select("stu_id", "stu_nm", "cls", "mks")
    .withColumnRenamed("stu_id", "student_id")
    .withColumnRenamed("stu_nm", "student_name")
    .withColumnRenamed("cls", "class_name")
    .withColumnRenamed("mks", "marks")
)

renamed_spark.show()
```

## What you learned

- Select the columns that the task needs.
- Rename unclear column names.
- Clear names make a table easier for other people to read.

## Practice

Rename `class_name` to `section`. Print the column names to check the change.
"""
            ),
            md(
                """
## LinkedIn post

Day 6 of 100: Data Engineering with Databricks

Today's topic: choosing and renaming columns.

The source table had short names: stu_id, stu_nm, cls, and mks. It also had an internal_note column that a marks report did not need.

I kept four columns and renamed them:

- stu_id became student_id
- stu_nm became student_name
- cls became class_name
- mks became marks

Clear column names help the next person understand the data.

In Databricks, Spark can select columns and rename them with withColumnRenamed().

Tomorrow: filtering rows.

#100DaysOfDataEngineering #Databricks #DataEngineering #Python #LearnInPublic
"""
            ),
        ],
    )


def day_07() -> None:
    save(
        "day_07_filter_rows.ipynb",
        [
            md(
                """
# Day 7 of 100: Filter rows

**100 Days of Data Engineering with Databricks**

## The idea

**Filtering** means keeping the rows that match a condition.

Example: show only students who scored 80 or more.
"""
            ),
            code(
                """
import pandas as pd

marks = pd.DataFrame(
    {
        "student_name": ["Asha", "Ravi", "Meera", "Kiran", "Zoya"],
        "class_name": ["10A", "10A", "10B", "10B", "10A"],
        "marks": [88, 74, 91, 65, 80],
    }
)

marks
"""
            ),
            md("## Keep students with marks of 80 or more"),
            code(
                """
high_marks = marks[marks["marks"] >= 80]
high_marks
"""
            ),
            md("## Keep students from class 10A"),
            code(
                """
class_10a = marks[marks["class_name"] == "10A"]
class_10a
"""
            ),
            md(
                """
## Use two conditions

`&` means both conditions must be true. Keep students from 10A who scored 80 or more.
"""
            ),
            code(
                """
result = marks[(marks["class_name"] == "10A") & (marks["marks"] >= 80)]
result
"""
            ),
            md(
                """
## The same idea in Databricks

```python
from pyspark.sql import functions as F

marks_spark = spark.createDataFrame(marks)

marks_spark.filter(F.col("marks") >= 80).show()

marks_spark.filter(
    (F.col("class_name") == "10A") & (F.col("marks") >= 80)
).show()
```

## What you learned

- A filter keeps rows that match a condition.
- `>=` means greater than or equal to.
- `&` combines two conditions that must both be true.

## Practice

Filter the table to students with marks below 75. Which students remain?
"""
            ),
            md(
                """
## LinkedIn post

Day 7 of 100: Data Engineering with Databricks

Today's topic: filtering rows.

Filtering keeps the rows that match a condition.

I used a marks table with 5 students.

- Marks of 80 or more: Asha, Meera, and Zoya
- Class 10A: Asha, Ravi, and Zoya
- Class 10A and marks of 80 or more: Asha and Zoya

In Databricks, Spark filters rows with filter().

That completes the first week of basics: data engineering, tables, CSV files, missing values, duplicates, columns, and filters.

#100DaysOfDataEngineering #Databricks #DataEngineering #Python #LearnInPublic
"""
            ),
        ],
    )


if __name__ == "__main__":
    day_01()
    day_02()
    day_03()
    day_04()
    day_05()
    day_06()
    day_07()
