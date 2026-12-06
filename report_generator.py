import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# --- Prompt Templates ---
# These are reusable templates with variables, like Django templates but for LLMs

OUTLINE_PROMPT = """You are a research report planner.
Given a topic, create a structured outline with exactly 4 sections.

Return ONLY a JSON array of section titles, nothing else.
Example: ["Introduction", "Current State", "Challenges", "Future Outlook"]

Topic: {topic}"""

SECTION_PROMPT = """You are a professional report writer.
Write a detailed section for a report.

Report topic: {topic}
Section title: {section_title}
Section number: {section_number} of {total_sections}

Write 150-200 words. Be specific, use facts, no fluff."""

SUMMARY_PROMPT = """You are a report editor.
Given the following report sections, write a 2-3 sentence executive summary.

Report topic: {topic}

Sections:
{all_sections}

Write ONLY the summary, nothing else."""

# --- Chain Step: Call LLM ---
def call_llm(prompt, temperature=0.7):
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=1024
    )
    return response.choices[0].message.content

# --- Chain: Generate Full Report ---
def generate_report(topic):
    print(f"\n{'='*50}")
    print(f"GENERATING REPORT: {topic}")
    print(f"{'='*50}")

    # Step 1: Generate outline
    print("\n[Step 1/3] Creating outline...")
    outline_prompt = OUTLINE_PROMPT.replace("{topic}", topic)
    outline_raw = call_llm(outline_prompt, temperature=0.3)

    import json
    try:
        sections = json.loads(outline_raw)
    except json.JSONDecodeError:
        # Fallback: extract from text
        sections = ["Introduction", "Key Developments", "Challenges", "Future Outlook"]
    
    print(f"  Outline: {sections}")

    # Step 2: Write each section
    print("\n[Step 2/3] Writing sections...")
    written_sections = []
    for i, section_title in enumerate(sections):
        print(f"  Writing: {section_title}...")
        section_prompt = SECTION_PROMPT.replace("{topic}", topic) \
                                       .replace("{section_title}", section_title) \
                                       .replace("{section_number}", str(i+1)) \
                                       .replace("{total_sections}", str(len(sections)))
        content = call_llm(section_prompt)
        written_sections.append((section_title, content))

    # Step 3: Generate summary
    print("\n[Step 3/3] Writing executive summary...")
    all_sections_text = ""
    for title, content in written_sections:
        all_sections_text += f"\n## {title}\n{content}\n"

    summary_prompt = SUMMARY_PROMPT.replace("{topic}", topic) \
                                   .replace("{all_sections}", all_sections_text)
    summary = call_llm(summary_prompt, temperature=0.3)

    # Assemble final report
    report = f"# {topic}\n\n"
    report += f"## Executive Summary\n{summary}\n\n"
    for title, content in written_sections:
        report += f"## {title}\n{content}\n\n"

    return report

# --- Main ---
if __name__ == "__main__":
    topic = input("Enter report topic: ").strip()
    if not topic:
        topic = "Artificial Intelligence in Healthcare"

    report = generate_report(topic)

    # Save to file
    filename = topic.lower().replace(" ", "_")[:30] + "_report.md"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n{'='*50}")
    print(f"Report saved to: {filename}")
    print(f"{'='*50}")
    print("\nPreview:")
    print(report[:500])
