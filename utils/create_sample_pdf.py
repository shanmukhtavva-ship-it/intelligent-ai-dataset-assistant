"""Helper script to generate a sample multi-page PDF brochure for Horizon University."""

from pathlib import Path
import pymupdf

from config import DATA_DIR


def create_sample_pdf(output_path: Path = DATA_DIR / "university_brochure.pdf") -> Path:
    """Create a realistic 2-page PDF brochure using PyMuPDF."""
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1_text = (
        "HORIZON UNIVERSITY - SCHOOL OF COMPUTING BROCHURE 2026\n\n"
        "About the BCA (Artificial Intelligence & Data Science) Program\n"
        "The Bachelor of Computer Applications (BCA) with specialization in Artificial "
        "Intelligence and Data Science is a 3-year (6-semester) undergraduate degree program "
        "designed to prepare students for careers in AI engineering, machine learning, and "
        "enterprise software development.\n\n"
        "Core Curriculum Highlights:\n"
        "- Semester 1 & 2: Python Programming, Discrete Mathematics, Data Structures, DBMS.\n"
        "- Semester 3 & 4: Machine Learning Foundations, Computer Networks, Cloud Computing, Big Data.\n"
        "- Semester 5 & 6: Deep Learning, Natural Language Processing, Retrieval-Augmented Generation, "
        "and a mandatory 6-month Industry Capstone Project.\n\n"
        "Campus Address:\n"
        "Horizon University Knowledge Park, Sector 14, Bengaluru - 560103, Karnataka, India.\n"
        "Admissions Helpline: +91-80-4090-2200 | Email: admissions@horizonuniversity.edu"
    )
    page1.insert_textbox(pymupdf.Rect(50, 50, 545, 792), page1_text, fontsize=11)

    page2 = doc.new_page()
    page2_text = (
        "RESEARCH CENTERS, SCHOLARSHIPS & INNOVATION GRANTS\n\n"
        "Student Innovation Micro-Grants:\n"
        "Final-year undergraduate teams building impactful AI or IoT prototypes can apply "
        "for seed micro-grants of up to INR 50,000 per team through the Horizon Innovation "
        "Incubator (HII). Proposals are reviewed twice a year in October and March.\n\n"
        "International Exchange Program:\n"
        "Top 5% performers at the end of Semester 4 are eligible for a one-semester student "
        "exchange program with partner universities in Germany and Singapore, with tuition "
        "covered under the Horizon Global Mobility Scholarship.\n\n"
        "Dean's Honor List:\n"
        "Students achieving an SGPA of 9.25 or higher in any semester without backlogs are "
        "inducted into the Dean's Honor List and receive an official certificate of merit."
    )
    page2.insert_textbox(pymupdf.Rect(50, 50, 545, 792), page2_text, fontsize=11)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    doc.close()
    return output_path


if __name__ == "__main__":
    path = create_sample_pdf()
    print(f"Generated sample PDF at: {path}")
