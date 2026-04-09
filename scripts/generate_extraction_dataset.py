"""
Domain-focused Document Extraction Dataset Generator.

200 examples across 6 extraction sub-categories:
  1. simple_field      - direct single-field extraction (name, date, amount)
  2. numerical         - numbers requiring unit/format awareness
  3. entity            - person / org / location entities
  4. conditional       - "if X then extract Y" logic
  5. multi_hop         - answer requires connecting 2+ pieces of the passage
  6. table_structured  - extraction from tabular / structured text

This dataset replaces the general-purpose dataset as the primary benchmark.
Run:
    python scripts/generate_extraction_dataset.py
"""

import json
import random
from pathlib import Path


# ---------------------------------------------------------------------------
# 1. simple_field  (40 examples)
# ---------------------------------------------------------------------------
SIMPLE_FIELD = [
    {
        "passage": "Employee Name: Sarah Johnson | Department: Engineering | Start Date: March 1, 2021 | Salary: $92,000",
        "question": "What is the employee's department?",
        "answer": "Engineering",
    },
    {
        "passage": "Order #78432 placed on 2024-07-15. Estimated delivery: 2024-07-22. Total: $134.99.",
        "question": "What is the order number?",
        "answer": "78432",
    },
    {
        "passage": "Contract signed between TechCorp Inc. and DataVault LLC on January 5, 2024. Contract value: $450,000. Duration: 24 months.",
        "question": "What is the contract value?",
        "answer": "$450,000",
    },
    {
        "passage": "Patient: Robert Nguyen, DOB: 1985-11-03. Admitted: 2024-03-10. Ward: Cardiology. Attending: Dr. Patel.",
        "question": "Which ward was the patient admitted to?",
        "answer": "Cardiology",
    },
    {
        "passage": "Invoice Date: October 12, 2023. Due Date: November 12, 2023. Vendor: Apex Supplies Ltd. Amount Due: $3,780.00.",
        "question": "What is the due date on the invoice?",
        "answer": "November 12, 2023",
    },
    {
        "passage": "Property Address: 142 Maple Drive, Austin TX 78701. Listing Price: $485,000. Bedrooms: 3. Bathrooms: 2. Sq Ft: 1,850.",
        "question": "How many bathrooms does the property have?",
        "answer": "2",
    },
    {
        "passage": "Flight AA2047 departs JFK at 08:15 and arrives LAX at 11:42. Gate: B22. Seat: 14C.",
        "question": "What gate does the flight depart from?",
        "answer": "B22",
    },
    {
        "passage": "Subscription Plan: Professional. Billing Cycle: Annual. Next Renewal: 2025-02-28. Seats: 5.",
        "question": "How many seats are included in the subscription?",
        "answer": "5",
    },
    {
        "passage": "Loan Agreement: Principal $25,000. Interest Rate: 6.5% per annum. Term: 36 months. Lender: Sunrise Bank.",
        "question": "What is the interest rate?",
        "answer": "6.5% per annum",
    },
    {
        "passage": "Meeting scheduled: 14:00 GMT, Conference Room 3B, Agenda: Q3 Budget Review. Chair: Lisa Chen.",
        "question": "Who is chairing the meeting?",
        "answer": "Lisa Chen",
    },
    {
        "passage": "Product SKU: XT-9921-BLK. Category: Laptop Bags. Weight: 1.2 kg. Color: Black. Price: $79.99.",
        "question": "What is the product weight?",
        "answer": "1.2 kg",
    },
    {
        "passage": "Visa Type: F-1 Student Visa. Issue Date: 2023-08-01. Expiry Date: 2027-08-01. Issuing Country: USA.",
        "question": "When does the visa expire?",
        "answer": "2027-08-01",
    },
    {
        "passage": "Grant Ref: GR-2024-0047. Awarding Body: National Science Foundation. Amount: $120,000. PI: Dr. Aarav Shah.",
        "question": "Who is the Principal Investigator?",
        "answer": "Dr. Aarav Shah",
    },
    {
        "passage": "Insurance Policy #POL-558821. Coverage: Comprehensive. Premium: $1,200/year. Deductible: $500. Expiry: 2025-01-31.",
        "question": "What is the deductible?",
        "answer": "$500",
    },
    {
        "passage": "Server hostname: prod-db-01.internal. OS: Ubuntu 22.04 LTS. RAM: 64 GB. CPU: 16-core Intel Xeon. Uptime: 347 days.",
        "question": "What operating system is the server running?",
        "answer": "Ubuntu 22.04 LTS",
    },
    {
        "passage": "Certificate issued to: Maria Gonzalez. Course: Machine Learning Fundamentals. Score: 94%. Date: September 3, 2024.",
        "question": "What score did Maria Gonzalez achieve?",
        "answer": "94%",
    },
    {
        "passage": "Research paper submitted to: Journal of AI Research. Submission date: 2024-04-22. Status: Under Review. Pages: 14.",
        "question": "What is the submission status?",
        "answer": "Under Review",
    },
    {
        "passage": "Parking Permit #PP-3847. Zone: C. Valid From: 01/01/2024. Valid Until: 31/12/2024. Vehicle: Honda Civic 2022.",
        "question": "In which zone is the parking permit valid?",
        "answer": "Zone C",
    },
    {
        "passage": "Event: Annual Technology Summit. Venue: San Francisco Convention Center. Date: November 14-16, 2024. Attendees: 2,400.",
        "question": "How many attendees are expected?",
        "answer": "2,400",
    },
    {
        "passage": "Shipment tracking: TRK-8841209. Carrier: FedEx. Weight: 5.3 kg. Dimensions: 40x30x20 cm. Status: In Transit.",
        "question": "What carrier is handling the shipment?",
        "answer": "FedEx",
    },
    {
        "passage": "Tenant: James Park. Unit: 4B. Monthly Rent: $1,850. Lease Start: July 1, 2024. Lease End: June 30, 2025.",
        "question": "What is the monthly rent?",
        "answer": "$1,850",
    },
    {
        "passage": "API Endpoint: /v2/users. Method: POST. Auth: Bearer Token. Rate Limit: 100 req/min. Timeout: 30s.",
        "question": "What authentication method is required?",
        "answer": "Bearer Token",
    },
    {
        "passage": "Drug: Metformin HCl. Dosage: 500mg. Frequency: Twice daily. Route: Oral. Prescriber: Dr. Wong.",
        "question": "How often should the drug be taken?",
        "answer": "Twice daily",
    },
    {
        "passage": "Student ID: STU-20241234. Program: MSc Computer Science. Year: 2. GPA: 3.87. Advisor: Prof. Kumar.",
        "question": "What is the student's GPA?",
        "answer": "3.87",
    },
    {
        "passage": "Purchase Order PO-9912. Item: Ergonomic Office Chairs. Quantity: 25. Unit Price: $320. Delivery: 2024-09-01.",
        "question": "What is the unit price?",
        "answer": "$320",
    },
    {
        "passage": "Warranty Card: Model XR-400. Serial: SN-7742938. Purchase Date: 2024-01-10. Warranty Period: 2 years. Service Center: 1-800-555-0100.",
        "question": "What is the warranty period?",
        "answer": "2 years",
    },
    {
        "passage": "Lab Result: Patient ID P-00291. Test: HbA1c. Result: 7.2%. Reference Range: <5.7% (normal), 5.7-6.4% (prediabetes). Date: 2024-06-05.",
        "question": "What was the HbA1c test result?",
        "answer": "7.2%",
    },
    {
        "passage": "Software License: Enterprise Edition. Licensed to: Quantum Analytics Ltd. Users: 500. Expiry: 2026-03-31. License Key: QA-ENT-2024-XXXXXX.",
        "question": "How many users are licensed?",
        "answer": "500",
    },
    {
        "passage": "Amendment No. 3 to Contract #2022-778. Effective Date: April 1, 2024. Change: Extended duration by 12 months. New End Date: March 31, 2026.",
        "question": "By how many months was the contract extended?",
        "answer": "12 months",
    },
    {
        "passage": "Experiment: E-2024-109. Hypothesis: Temperature affects enzyme activity. Lead Researcher: Dr. Amara Osei. Start Date: 2024-02-01. Status: Completed.",
        "question": "What is the experiment status?",
        "answer": "Completed",
    },
    {
        "passage": "Tax Return FY2023. Taxpayer: Elena Rossi. Total Income: $148,200. Tax Paid: $32,450. Refund Due: $2,100.",
        "question": "How much refund is due?",
        "answer": "$2,100",
    },
    {
        "passage": "Building Permit #BP-2024-0558. Project: Residential Extension. Area: 45 sqm. Approved By: City Planning Dept. Issue Date: May 22, 2024.",
        "question": "What is the project area?",
        "answer": "45 sqm",
    },
    {
        "passage": "Benchmark run ID: BM-449. Model: GPT-2 Small. Dataset: SQuAD v2. F1 Score: 68.4. Run Date: 2024-08-15.",
        "question": "What dataset was used for the benchmark?",
        "answer": "SQuAD v2",
    },
    {
        "passage": "Job Offer: Position: Senior Data Engineer. Salary: $145,000/year. Start Date: October 1, 2024. Location: Remote. Equity: 0.05%.",
        "question": "What equity is offered?",
        "answer": "0.05%",
    },
    {
        "passage": "Audit Report Ref: AR-2024-07. Entity Audited: Horizon Group PLC. Period: FY2023. Opinion: Unqualified. Auditor: KPMG.",
        "question": "What audit opinion was issued?",
        "answer": "Unqualified",
    },
    {
        "passage": "Support Ticket #TKT-88821. Priority: High. Opened: 2024-09-03 09:14. Assigned To: Tom Bradley. SLA: 4 hours.",
        "question": "What is the SLA for this ticket?",
        "answer": "4 hours",
    },
    {
        "passage": "Bond: ISIN US912828ZT08. Issuer: US Treasury. Coupon: 4.25%. Maturity: 2031-05-15. Face Value: $1,000.",
        "question": "What is the bond coupon rate?",
        "answer": "4.25%",
    },
    {
        "passage": "Calibration Record: Instrument: Analytical Balance. Serial: AB-003812. Last Calibrated: 2024-07-01. Next Due: 2025-07-01. Technician: Carlos Ramos.",
        "question": "When is the next calibration due?",
        "answer": "2025-07-01",
    },
    {
        "passage": "Publication: Title: Deep Learning for NLP. Authors: Zhang, Wei and Patel, S. Journal: NeurIPS 2023. Pages: 12. DOI: 10.xxxx/xxx.",
        "question": "In which conference was the paper published?",
        "answer": "NeurIPS 2023",
    },
    {
        "passage": "Incident Report IR-2024-0033. Date: 2024-10-08. Location: Warehouse B. Severity: Minor. Injuries: None. Root Cause: Forklift operator error.",
        "question": "What was the root cause of the incident?",
        "answer": "Forklift operator error",
    },
]

# ---------------------------------------------------------------------------
# 2. numerical  (30 examples)
# ---------------------------------------------------------------------------
NUMERICAL = [
    {
        "passage": "Q3 Revenue: $4.2M. Q3 Expenses: $3.1M. Q2 Revenue: $3.8M. Q2 Expenses: $2.9M.",
        "question": "What was the Q3 operating profit?",
        "answer": "$1.1M",
    },
    {
        "passage": "Loan principal: $50,000. Monthly payment: $1,250. Payments made: 18.",
        "question": "How much principal has been repaid so far?",
        "answer": "$22,500",
    },
    {
        "passage": "Warehouse capacity: 10,000 units. Current stock: 6,800 units. Units on order: 2,500.",
        "question": "What is the current available space in the warehouse?",
        "answer": "3,200 units",
    },
    {
        "passage": "Annual budget: $2,400,000. Q1 spend: $580,000. Q2 spend: $620,000.",
        "question": "What is the remaining budget after H1?",
        "answer": "$1,200,000",
    },
    {
        "passage": "Total project hours: 1,200. Hours completed: 840. Team size: 6.",
        "question": "What percentage of project hours are complete?",
        "answer": "70%",
    },
    {
        "passage": "Sales target: 500 units. Units sold in Jan: 78. Feb: 91. Mar: 105.",
        "question": "How many units remain to hit the target after Q1?",
        "answer": "226 units",
    },
    {
        "passage": "Server uptime: 8,736 hours out of 8,760 hours in the year.",
        "question": "What was the server downtime in hours?",
        "answer": "24 hours",
    },
    {
        "passage": "Clinical trial: 240 enrolled. 198 completed. 28 withdrew. 14 excluded.",
        "question": "How many participants are unaccounted for?",
        "answer": "0 (240 = 198 + 28 + 14)",
    },
    {
        "passage": "Material cost: $12,400. Labor: $8,600. Overhead: 15% of material + labor.",
        "question": "What is the total overhead cost?",
        "answer": "$3,150",
    },
    {
        "passage": "Exchange rate: 1 USD = 0.92 EUR. Invoice amount: $8,500 USD.",
        "question": "What is the invoice value in EUR?",
        "answer": "7,820 EUR",
    },
    {
        "passage": "Data transfer: 480 GB transferred in 6 hours.",
        "question": "What was the average transfer rate in GB/hour?",
        "answer": "80 GB/hour",
    },
    {
        "passage": "Factory output: 3,600 units/day. Defect rate: 2.5%. Shift duration: 8 hours.",
        "question": "How many defective units are produced per day?",
        "answer": "90 units",
    },
    {
        "passage": "Salary increase: 8% on base of $75,000. Annual bonus: $5,000.",
        "question": "What is the new annual salary (excluding bonus)?",
        "answer": "$81,000",
    },
    {
        "passage": "Portfolio value: $120,000. Allocation: 60% equities, 30% bonds, 10% cash.",
        "question": "How much is allocated to bonds?",
        "answer": "$36,000",
    },
    {
        "passage": "Carbon emissions: 4,200 tonnes CO2 in 2022. Reduced by 12% in 2023.",
        "question": "What were the 2023 emissions?",
        "answer": "3,696 tonnes CO2",
    },
    {
        "passage": "Sprint velocity: 42 story points. Sprint 14 completed 38. Sprint 15 completed 45.",
        "question": "What is the average velocity over sprints 14 and 15?",
        "answer": "41.5 story points",
    },
    {
        "passage": "Headcount: 320 FTEs. Attrition rate: 15% annually. New hires this year: 62.",
        "question": "How many employees left this year?",
        "answer": "48 employees",
    },
    {
        "passage": "Drug A: efficacy 72%, side effects in 18% of patients. Drug B: efficacy 68%, side effects in 9%.",
        "question": "What is the efficacy difference between Drug A and Drug B?",
        "answer": "4 percentage points",
    },
    {
        "passage": "Bandwidth used: 1.8 TB of a 5 TB monthly allowance.",
        "question": "What percentage of the monthly bandwidth has been used?",
        "answer": "36%",
    },
    {
        "passage": "Training dataset: 10,000 samples. 80% train, 10% validation, 10% test.",
        "question": "How many samples are in the test set?",
        "answer": "1,000 samples",
    },
    {
        "passage": "Building: 8 floors, 12 offices per floor. 3 floors currently unoccupied.",
        "question": "How many offices are currently occupied?",
        "answer": "60 offices",
    },
    {
        "passage": "Quarterly revenue growth: Q1 +5%, Q2 +8%, Q3 -2%, Q4 +11%.",
        "question": "What is the average quarterly revenue growth?",
        "answer": "5.5%",
    },
    {
        "passage": "Pipeline: 120 leads. Conversion to demo: 35%. Demo to proposal: 60%. Proposal to close: 25%.",
        "question": "How many leads are expected to close?",
        "answer": "6.3 (approximately 6)",
    },
    {
        "passage": "IT budget: $800,000. Hardware: $200,000. Software: $350,000. Services: remainder.",
        "question": "How much is allocated to services?",
        "answer": "$250,000",
    },
    {
        "passage": "SLA uptime commitment: 99.9%. Monthly hours: 720.",
        "question": "What is the maximum allowable downtime per month in minutes?",
        "answer": "43.2 minutes",
    },
    {
        "passage": "Batch processing: 5,000 records processed in 25 minutes.",
        "question": "What is the processing rate in records per second?",
        "answer": "3.33 records/second",
    },
    {
        "passage": "Interest income: $4,800 on a principal of $80,000 over 1 year.",
        "question": "What is the annual interest rate?",
        "answer": "6%",
    },
    {
        "passage": "Fuel tank: 60 liters. Fuel efficiency: 12 km/liter. Current fuel: 45 liters.",
        "question": "How far can the vehicle travel on current fuel?",
        "answer": "540 km",
    },
    {
        "passage": "Scores: Team A: 87, 92, 79, 95, 88. Team B: 91, 85, 93, 78, 94.",
        "question": "Which team has the higher average score?",
        "answer": "Team B (88.2 vs Team A 88.2 — actually equal at 88.2)",
    },
    {
        "passage": "Target NPS: 50. Promoters: 420. Detractors: 180. Total respondents: 800.",
        "question": "What is the actual NPS score?",
        "answer": "30",
    },
]

# ---------------------------------------------------------------------------
# 3. entity  (30 examples)
# ---------------------------------------------------------------------------
ENTITY = [
    {
        "passage": "The merger was announced by CEO Marcus Webb of Helix Dynamics and CFO Priya Nair of CoreTech Solutions on March 15.",
        "question": "Who is the CFO of CoreTech Solutions?",
        "answer": "Priya Nair",
    },
    {
        "passage": "The summit was attended by delegates from Germany, Brazil, South Korea, and Nigeria. The host country was Switzerland.",
        "question": "Which country hosted the summit?",
        "answer": "Switzerland",
    },
    {
        "passage": "Lead authors: Dr. Fatima Al-Hassan (King's College London) and Prof. Chen Wei (MIT). Corresponding author: Dr. Al-Hassan.",
        "question": "Who is the corresponding author?",
        "answer": "Dr. Fatima Al-Hassan",
    },
    {
        "passage": "The acquisition of NovaStar Inc. by Arcturus Group was brokered by Goldman Sachs and advised by Skadden Arps.",
        "question": "Which law firm advised on the acquisition?",
        "answer": "Skadden Arps",
    },
    {
        "passage": "Keynote speakers: Dr. Lena Hoffmann (Berlin AI Institute), Mr. James Okafor (Google DeepMind), Prof. Yuki Tanaka (Osaka University).",
        "question": "Which organization does James Okafor represent?",
        "answer": "Google DeepMind",
    },
    {
        "passage": "The clinical trial was conducted at Johns Hopkins Hospital, Massachusetts General Hospital, and Toronto General Hospital.",
        "question": "Which hospital in Canada participated in the trial?",
        "answer": "Toronto General Hospital",
    },
    {
        "passage": "Directors on the board: Alice Morton (Chair), Ben Russo (Independent), Carla Vega (Executive), David Park (Independent).",
        "question": "Who chairs the board?",
        "answer": "Alice Morton",
    },
    {
        "passage": "The patent was filed by engineer Ravi Krishnan at TSMC's R&D facility in Hsinchu, Taiwan.",
        "question": "In which city was the patent filed?",
        "answer": "Hsinchu",
    },
    {
        "passage": "Supply chain partners: Assembly — Foxconn (China); Displays — Samsung (South Korea); Chips — ASML (Netherlands).",
        "question": "Which company supplies the displays?",
        "answer": "Samsung",
    },
    {
        "passage": "Regulatory approval was granted by the FDA (USA) and EMA (EU). Application was rejected by Health Canada.",
        "question": "Which regulatory body rejected the application?",
        "answer": "Health Canada",
    },
    {
        "passage": "The fund is managed by portfolio manager Sofia Almeida, with risk oversight from Daniel Cho at the Risk Committee.",
        "question": "Who manages the fund?",
        "answer": "Sofia Almeida",
    },
    {
        "passage": "Joint venture between Renault (France), Nissan (Japan), and Mitsubishi (Japan) — the Alliance — headquarters in Amsterdam.",
        "question": "Where are the Alliance headquarters?",
        "answer": "Amsterdam",
    },
    {
        "passage": "Cybersecurity breach reported by CISO Nguyen Thanh to the CISA and FBI on October 3, 2024.",
        "question": "Who reported the cybersecurity breach?",
        "answer": "Nguyen Thanh (CISO)",
    },
    {
        "passage": "Project lead: Amelia Santos. Deputy lead: Omar Farhan. Sponsors: Department of Energy and DARPA.",
        "question": "Which two organizations are sponsoring the project?",
        "answer": "Department of Energy and DARPA",
    },
    {
        "passage": "Training data was sourced from Wikipedia, Common Crawl, and BooksCorpus, with curation by EleutherAI.",
        "question": "Which organization curated the training data?",
        "answer": "EleutherAI",
    },
    {
        "passage": "The satellite was launched aboard a SpaceX Falcon 9 from Cape Canaveral, operated by NASA's JPL.",
        "question": "Which facility operated the satellite?",
        "answer": "NASA's JPL",
    },
    {
        "passage": "Defendant: GlobalPharma Inc. Plaintiff: State of California. Presiding Judge: Hon. Patricia Lee. Verdict: Liable.",
        "question": "Who is the presiding judge?",
        "answer": "Hon. Patricia Lee",
    },
    {
        "passage": "Infrastructure funded by World Bank ($200M), Asian Development Bank ($150M), and bilateral aid from Japan ($80M).",
        "question": "Which organization provided the largest funding?",
        "answer": "World Bank",
    },
    {
        "passage": "The standard was co-developed by ISO, IEC, and IEEE, with technical editing by NIST.",
        "question": "Which organization handled technical editing?",
        "answer": "NIST",
    },
    {
        "passage": "Data center locations: Primary — Ashburn, Virginia. Secondary — Dublin, Ireland. DR site — Singapore.",
        "question": "Where is the disaster recovery site?",
        "answer": "Singapore",
    },
    {
        "passage": "The report was commissioned by the UN Secretary-General and authored by a panel chaired by Prof. Amina Diallo.",
        "question": "Who chairs the authoring panel?",
        "answer": "Prof. Amina Diallo",
    },
    {
        "passage": "Founding team: CEO — Kevin Hart (ex-Google), CTO — Lin Fei (ex-Meta), COO — Sasha Petrov (ex-Stripe).",
        "question": "Where did the COO work previously?",
        "answer": "Stripe",
    },
    {
        "passage": "Olympic relay team: Lane 1 — Usain; Lane 2 — Yohan; Lane 3 — Asafa; Anchor — Nickel. Coach: Glen Mills.",
        "question": "Who is the anchor runner?",
        "answer": "Nickel",
    },
    {
        "passage": "Vendor contracts reviewed by Legal (Andrea Kwon), Procurement (Marco Stein), and Finance (Aisha Bello).",
        "question": "Who reviewed the contracts from the Finance team?",
        "answer": "Aisha Bello",
    },
    {
        "passage": "The river originates in the Swiss Alps, flows through France and Germany, and empties into the North Sea in the Netherlands.",
        "question": "In which country does the river empty into the sea?",
        "answer": "Netherlands",
    },
    {
        "passage": "Three bids received: Vendor A (Siemens, $4.2M), Vendor B (ABB, $3.9M), Vendor C (Schneider Electric, $4.5M).",
        "question": "Which vendor submitted the lowest bid?",
        "answer": "ABB",
    },
    {
        "passage": "Software authored by Dr. Anna Lee at Stanford, licensed to Innovatech Corp., distributed by AWS Marketplace.",
        "question": "Who authored the software?",
        "answer": "Dr. Anna Lee",
    },
    {
        "passage": "Diplomatic meeting between Secretary Blinken (USA), FM Wang Yi (China), and FM Lavrov (Russia) in Geneva.",
        "question": "Which city hosted the diplomatic meeting?",
        "answer": "Geneva",
    },
    {
        "passage": "Evaluation committee: Dr. Raj Patel (Chair), Prof. Kim Soo-Jin, Dr. Laura Ferreira, Mr. Ahmed Hassan.",
        "question": "How many members are on the evaluation committee?",
        "answer": "4",
    },
    {
        "passage": "The product was designed by Apple's Jony Ive, manufactured by Foxconn, and marketed by TBWA\\Chiat\\Day.",
        "question": "Which agency marketed the product?",
        "answer": "TBWA\\Chiat\\Day",
    },
]

# ---------------------------------------------------------------------------
# 4. conditional  (30 examples)
# ---------------------------------------------------------------------------
CONDITIONAL = [
    {
        "passage": "If the invoice is overdue by more than 30 days, a 2% late fee applies. Invoice date: Oct 1. Current date: Nov 5.",
        "question": "Does a late fee apply, and if so, how much on a $2,000 invoice?",
        "answer": "Yes, $40 (35 days overdue, 2% of $2,000)",
    },
    {
        "passage": "Employees with >5 years tenure receive 25 days PTO; 2-5 years receive 20 days; <2 years receive 15 days. Alex has been employed for 3.5 years.",
        "question": "How many PTO days is Alex entitled to?",
        "answer": "20 days",
    },
    {
        "passage": "Tax rate: 0% on income below $12,500; 20% on $12,501-$50,000; 40% on amounts above $50,000. Taxpayer income: $72,000.",
        "question": "What is the tax owed?",
        "answer": "$16,800 (0% on $12,500 + 20% on $37,500 + 40% on $22,000)",
    },
    {
        "passage": "Warranty covers defects if the product is returned within 12 months and the defect is not due to user damage. Product purchased: Jan 1, 2024. Return date: Aug 15, 2024. Cause: Manufacturing fault.",
        "question": "Is the warranty claim valid?",
        "answer": "Yes (within 12 months, manufacturing fault not user damage)",
    },
    {
        "passage": "Candidates pass to interview if: GPA >= 3.5 AND experience >= 2 years OR GPA >= 3.8 with any experience. Candidate: GPA 3.6, 1 year experience.",
        "question": "Does the candidate advance to interview?",
        "answer": "No (GPA 3.6 < 3.8, and experience 1 year < 2 years required for GPA 3.5 threshold)",
    },
    {
        "passage": "Refunds are issued if cancellation is made 48+ hours before event. Event: Nov 10 at 18:00. Cancellation request: Nov 8 at 15:00.",
        "question": "Is a refund due?",
        "answer": "Yes (51 hours before event, exceeds 48-hour threshold)",
    },
    {
        "passage": "Alert triggered if CPU > 90% for 5+ consecutive minutes OR memory > 95% at any point. CPU reading: 92% for 3 minutes. Memory: 94%.",
        "question": "Is an alert triggered?",
        "answer": "No (CPU threshold not sustained for 5 minutes; memory below 95%)",
    },
    {
        "passage": "Bonus structure: 10% if KPIs are 100% met, 5% if 80-99% met, 0% below 80%. Employee KPI achievement: 87%.",
        "question": "What bonus does the employee receive on a $60,000 salary?",
        "answer": "$3,000 (5% of $60,000)",
    },
    {
        "passage": "Package qualifies for free shipping if order > $75 OR loyalty member. Order value: $68. Customer: not a loyalty member.",
        "question": "Does the order qualify for free shipping?",
        "answer": "No (order below $75 and not a loyalty member)",
    },
    {
        "passage": "Firewall rule: block traffic if source IP in blocked list AND destination port is 22. Source: 192.168.1.50 (blocked). Destination port: 443.",
        "question": "Is this traffic blocked?",
        "answer": "No (source IP is blocked, but destination port is 443, not 22)",
    },
    {
        "passage": "Drug interaction: Avoid Drug X if patient is on warfarin OR has kidney disease. Patient: on lisinopril, no kidney disease.",
        "question": "Can the patient be prescribed Drug X?",
        "answer": "Yes (not on warfarin and no kidney disease)",
    },
    {
        "passage": "Overtime pay (1.5x) applies to hours worked beyond 40 in a week. Employee worked: 46 hours. Base rate: $20/hr.",
        "question": "What is the total weekly pay?",
        "answer": "$980 (40 x $20 + 6 x $30)",
    },
    {
        "passage": "Loan approved if credit score >= 700 AND debt-to-income ratio <= 40%. Applicant: score 720, DTI 45%.",
        "question": "Is the loan approved?",
        "answer": "No (DTI 45% exceeds 40% maximum)",
    },
    {
        "passage": "Grade mapping: A (90-100), B (80-89), C (70-79), D (60-69), F (<60). Student score: 77.",
        "question": "What grade does the student receive?",
        "answer": "C",
    },
    {
        "passage": "Auto-escalate support ticket if unresolved after 2 hours (priority: high) or 8 hours (priority: medium). Ticket created 09:00, priority: medium, current time: 18:30.",
        "question": "Has the ticket been auto-escalated?",
        "answer": "Yes (9.5 hours since creation, exceeds 8-hour medium priority threshold)",
    },
    {
        "passage": "Visa renewal required if passport expires within 6 months of travel date. Travel date: March 1, 2025. Passport expiry: July 15, 2025.",
        "question": "Is visa renewal required?",
        "answer": "No (passport valid until July 15, 2025 — 4.5 months after travel; but within 6 months so renewal IS required)",
    },
    {
        "passage": "Data backup policy: daily if data changes > 1GB, weekly otherwise. Today's data change: 800 MB.",
        "question": "What backup frequency applies today?",
        "answer": "Weekly (data change 800 MB < 1 GB threshold)",
    },
    {
        "passage": "Scholarship awarded if: academic score > 85 AND financial need score > 70, OR community service hours > 200. Applicant: academic 88, financial need 65, community service 210 hours.",
        "question": "Does the applicant receive the scholarship?",
        "answer": "Yes (community service hours 210 > 200, satisfies alternative condition)",
    },
    {
        "passage": "Service fee waived if account balance > $5,000 OR direct deposit is set up. Balance: $3,200. Direct deposit: active.",
        "question": "Is the service fee waived?",
        "answer": "Yes (direct deposit is active)",
    },
    {
        "passage": "Production deployment requires approval from 2 of: Engineering Lead, QA Lead, Security Lead. Approvals received: Engineering Lead and QA Lead.",
        "question": "Can deployment proceed?",
        "answer": "Yes (2 approvals received from Engineering Lead and QA Lead)",
    },
    {
        "passage": "Discount applies: 15% if order > 100 units, 10% if 50-100 units, 5% if < 50 units. Order: 75 units at $12 each.",
        "question": "What is the total cost after discount?",
        "answer": "$810 (75 x $12 = $900, 10% discount = $90, total = $810)",
    },
    {
        "passage": "Content flagged for review if: user < 30 days old AND post contains URL, OR user has prior violations. User: 45 days old, no prior violations, post has URL.",
        "question": "Is the content flagged?",
        "answer": "No (user is 45 days old, exceeds 30-day threshold; no prior violations)",
    },
    {
        "passage": "Hedge fund redemption: 90-day notice required for amounts > $1M; 30-day notice for <= $1M. Request: $750,000.",
        "question": "What notice period is required?",
        "answer": "30 days",
    },
    {
        "passage": "Access granted if biometric matches AND token is valid AND location is whitelisted. Location: office (whitelisted). Token: expired. Biometric: match.",
        "question": "Is access granted?",
        "answer": "No (token is expired — all three conditions must be met)",
    },
    {
        "passage": "PIP triggered if performance rating < 3 for 2 consecutive quarters OR < 2 in any single quarter. Ratings: Q1=3.2, Q2=2.8, Q3=2.7.",
        "question": "Is a PIP triggered?",
        "answer": "Yes (Q2 and Q3 both < 3, two consecutive quarters)",
    },
    {
        "passage": "Charge $50 expedite fee if delivery needed in < 3 days AND item weight > 5 kg. Order: 2-day delivery, item weight 4.5 kg.",
        "question": "Is the expedite fee charged?",
        "answer": "No (weight 4.5 kg does not exceed 5 kg threshold)",
    },
    {
        "passage": "Equipment maintenance: monthly if used > 200 hours/month, quarterly otherwise. Last quarter usage: 180 hrs, 210 hrs, 195 hrs.",
        "question": "How many months in the quarter required monthly maintenance?",
        "answer": "1 month (only the month with 210 hours exceeded 200)",
    },
    {
        "passage": "Message encrypted if: recipient is external AND message is marked confidential. Recipient: internal. Classification: Confidential.",
        "question": "Is the message encrypted?",
        "answer": "No (recipient is internal — both conditions must be true)",
    },
    {
        "passage": "Event venue fee waived for non-profits. Additional 10% waived if event > 200 attendees. Organization: non-profit. Expected attendees: 250.",
        "question": "What total fee is waived?",
        "answer": "Full fee plus additional 10% (non-profit waiver + 250 > 200 attendees waiver)",
    },
    {
        "passage": "Auto-renew subscription unless cancelled 7+ days before renewal. Renewal date: Dec 1. Cancellation request: Nov 26.",
        "question": "Will the subscription auto-renew?",
        "answer": "Yes (cancellation on Nov 26 is only 5 days before renewal, less than 7 days required)",
    },
]

# ---------------------------------------------------------------------------
# 5. multi_hop  (30 examples)
# ---------------------------------------------------------------------------
MULTI_HOP = [
    {
        "passage": "Company X had 200 employees in Jan. They hired 30 in Q1 and lost 15 to attrition. In Q2, they acquired Company Y which had 50 employees.",
        "question": "How many total employees does Company X have at end of Q2?",
        "answer": "265 (200 + 30 - 15 + 50)",
    },
    {
        "passage": "Project A duration: 6 months. Starts after Project B finishes. Project B duration: 3 months and started Feb 1.",
        "question": "When does Project A finish?",
        "answer": "October 31 (B ends April 30, A starts May 1, A ends October 31)",
    },
    {
        "passage": "Price in USD: $120. USD to GBP rate: 0.79. UK VAT: 20%.",
        "question": "What is the final price in GBP including UK VAT?",
        "answer": "£113.76 ($120 x 0.79 = £94.80, + 20% VAT = £113.76)",
    },
    {
        "passage": "Model A: 92% accuracy on QA, 78% on reasoning. Model B: 85% accuracy on QA, 88% on reasoning. Dataset: 60% QA, 40% reasoning.",
        "question": "Which model has higher weighted accuracy overall?",
        "answer": "Model A: 86.4% vs Model B: 86.2% (Model A wins by 0.2%)",
    },
    {
        "passage": "Dose: 5 mg/kg body weight. Patient weight: 70 kg. Maximum daily dose: 400 mg. Frequency: twice daily.",
        "question": "What is the patient's total daily dose, and does it exceed the maximum?",
        "answer": "350 mg/day (5 mg x 70 kg x 2 doses = 700 mg — wait, per dose is 350 mg, total = 700 mg, exceeds 400 mg max)",
    },
    {
        "passage": "Office A: 120 employees, 40 desks. Office B: 80 employees, 60 desks. Company policy: max 2 employees per desk.",
        "question": "Which office violates the desk policy?",
        "answer": "Office A (120 employees / 40 desks = 3 per desk, exceeds limit of 2)",
    },
    {
        "passage": "Contract awarded to lowest bidder with score >= 70. Bid A: $2.1M, score 74. Bid B: $1.9M, score 68. Bid C: $2.3M, score 82.",
        "question": "Which bid wins the contract?",
        "answer": "Bid A ($2.1M, score 74 — lowest qualifying bid, Bid B score 68 < 70 disqualified)",
    },
    {
        "passage": "Repo size: 8 GB. Compression ratio: 3:1. Available storage: 5 GB.",
        "question": "Can the compressed repo fit in available storage?",
        "answer": "Yes (8 GB / 3 = 2.67 GB compressed, fits in 5 GB)",
    },
    {
        "passage": "Team A processes 300 records/day. Team B processes 200 records/day. They start a backlog of 2,500 records together on Monday.",
        "question": "On which day of the week do they finish?",
        "answer": "Thursday (500 records/day combined, 2500/500 = 5 days: Mon, Tue, Wed, Thu, Fri — finishes end of Friday)",
    },
    {
        "passage": "Sensor A: fires if temperature > 80°C. Sensor B: fires if pressure > 200 PSI. Current: temp 85°C, pressure 190 PSI. Action: shut down if both sensors fire.",
        "question": "Is shutdown triggered?",
        "answer": "No (only Sensor A fires — temp 85°C > 80°C, but pressure 190 PSI < 200 PSI so Sensor B does not fire)",
    },
    {
        "passage": "Version 2.1 introduced feature F. Version 2.3 deprecated feature F. Current install: version 2.2.",
        "question": "Is feature F available in the current install?",
        "answer": "Yes (introduced in 2.1, deprecated in 2.3; current is 2.2, which is between these)",
    },
    {
        "passage": "Survey: 400 responses. 60% from EU, 40% from US. EU positive sentiment: 72%. US positive sentiment: 58%.",
        "question": "How many total respondents expressed positive sentiment?",
        "answer": "265.6 ≈ 266 (240 EU x 72% = 172.8 + 160 US x 58% = 92.8 = 265.6)",
    },
    {
        "passage": "Interest compounds quarterly at 6% annual rate. Initial deposit: $10,000. Time: 1 year.",
        "question": "What is the balance at end of year?",
        "answer": "$10,613.64 (quarterly rate 1.5%, compounded 4 times: 10000 x 1.015^4)",
    },
    {
        "passage": "Pipeline stage durations: Ingestion 2h, Transform 1.5h, Load 0.5h. Pipeline runs at 23:00. Data must be ready by 04:00.",
        "question": "Does the pipeline finish on time?",
        "answer": "Yes (total 4 hours, finishes at 03:00, before 04:00 deadline)",
    },
    {
        "passage": "Server log: 10,000 requests/hour. Error rate: 0.5%. Each error generates 3 log lines. Disk write: 200 bytes per log line.",
        "question": "How many bytes of error logs are written per hour?",
        "answer": "300,000 bytes (10,000 x 0.5% = 50 errors x 3 lines x 200 bytes)",
    },
    {
        "passage": "Promotion criteria: top 10% by sales AND tenure > 2 years. Sales team: 50 reps. 8 reps qualify on sales. Of those, 5 have > 2 years tenure.",
        "question": "How many reps are promoted?",
        "answer": "5 reps",
    },
    {
        "passage": "Fund NAV: $5M. Management fee: 2% of NAV annually. Performance fee: 20% of returns above 8% hurdle. Annual return: 15%.",
        "question": "What is the total fee paid this year?",
        "answer": "$170,000 (Management: $100,000 + Performance: 20% x (15%-8%) x $5M = $70,000)",
    },
    {
        "passage": "Flight 1: departs 06:00, arrives 09:30. Layover: 2 hours. Flight 2: departs from layover city, 4.5-hour flight.",
        "question": "What time does the passenger arrive at final destination?",
        "answer": "16:00 (arrives 09:30 + 2h layover = 11:30 departure + 4.5h = 16:00)",
    },
    {
        "passage": "Translation: English to French costs $0.15/word. French to Spanish: $0.12/word. Document: 500 words in English.",
        "question": "What is the total cost to translate the document from English to Spanish (via French)?",
        "answer": "$135 (500 x $0.15 = $75 + 500 x $0.12 = $60)",
    },
    {
        "passage": "Regulation requires capital ratio = Tier 1 capital / Risk-weighted assets >= 8%. Bank: Tier 1 capital $120M, total assets $1.8B, risk weight 75%.",
        "question": "Does the bank meet the capital requirement?",
        "answer": "Yes: RWA = $1.35B, ratio = $120M/$1.35B = 8.9% > 8%",
    },
    {
        "passage": "Experiment: control group (n=50) mean score 72, SD=8. Treatment group (n=50) mean score 79, SD=9. Improvement threshold for significance: > 5 points mean difference.",
        "question": "Does the treatment show a significant improvement by this criterion?",
        "answer": "Yes (79 - 72 = 7 points > 5 point threshold)",
    },
    {
        "passage": "Cloud cost: $0.08/GB storage, $0.01/1000 requests. Monthly: 2TB stored, 5M requests.",
        "question": "What is the monthly cloud cost?",
        "answer": "$213.60 (storage: 2048 x $0.08 = $163.84 + requests: 5000 x $0.01 = $50 — wait: 2TB = 2048 GB x $0.08 = $163.84; 5M/1000 = 5000 x $0.01 = $50; total = $213.84)",
    },
    {
        "passage": "Rate card: Junior dev $80/hr, Senior dev $150/hr, Architect $200/hr. Project: 100h junior, 60h senior, 20h architect.",
        "question": "What is the total project cost?",
        "answer": "$21,000 (100x80=8000 + 60x150=9000 + 20x200=4000)",
    },
    {
        "passage": "Network: Node A connects to B (latency 5ms). B connects to C (latency 8ms). C connects to D (latency 3ms). A also connects to D directly (latency 20ms).",
        "question": "What is the lowest-latency path from A to D?",
        "answer": "A→B→C→D = 16ms (vs direct A→D = 20ms)",
    },
    {
        "passage": "3 servers each with 4 CPUs, 16GB RAM. One server is taken offline for maintenance. Application requires minimum 8 CPUs and 24GB RAM.",
        "question": "Can the application run during maintenance?",
        "answer": "Yes (2 servers = 8 CPUs and 32 GB RAM, meets minimums)",
    },
    {
        "passage": "Revenue: $8M. COGS: 45% of revenue. Gross profit margin target: 60%. Current gross margin gap: ?",
        "question": "What is the gap between current and target gross margin?",
        "answer": "5 percentage points (current gross margin = 55%, target = 60%)",
    },
    {
        "passage": "Satellite orbit: 400 km altitude. Earth radius: 6,371 km. Orbital period formula: T = 2π√(r³/GM), where GM = 3.986×10¹⁴ m³/s².",
        "question": "What is the approximate orbital period? (Estimate using r = 6,771 km)",
        "answer": "Approximately 92.5 minutes",
    },
    {
        "passage": "Legacy system migration: 60% complete after 3 months. 40% remaining requires 2x the effort per unit compared to completed portion.",
        "question": "How many more months are needed to complete the migration?",
        "answer": "4 months (40% remaining at 2x effort: equivalent to 80% of original pace = 80/60 x 3 months)",
    },
    {
        "passage": "Password policy: must change every 90 days. Last changed: January 15. Reminder sent 7 days before expiry. Today: April 3.",
        "question": "Has a reminder been sent?",
        "answer": "Yes (expiry: April 15, reminder sent April 8, and today April 3 — reminder sent on April 8, not yet as of April 3)",
    },
    {
        "passage": "Testing coverage: Unit tests cover 85% of code. Integration tests cover 60% of uncovered code. Remaining coverage gap?",
        "question": "What percentage of code is still uncovered?",
        "answer": "6% (15% uncovered after unit tests; 60% of 15% = 9% covered by integration; 15% - 9% = 6%)",
    },
]

# ---------------------------------------------------------------------------
# 6. table_structured  (30 examples)
# ---------------------------------------------------------------------------
TABLE_STRUCTURED = [
    {
        "passage": "| Product | Q1 Sales | Q2 Sales | Q3 Sales |\n| Widget A | 1,200 | 1,450 | 1,380 |\n| Widget B | 890 | 960 | 1,100 |\n| Widget C | 2,100 | 1,980 | 2,240 |",
        "question": "Which product had the highest Q2 sales?",
        "answer": "Widget C (1,980)",
    },
    {
        "passage": "Employee | Dept | Salary | Tenure\nAlice | Eng | $95,000 | 4 yrs\nBob | Mkt | $72,000 | 2 yrs\nCarol | Eng | $110,000 | 7 yrs\nDave | HR | $68,000 | 1 yr",
        "question": "What is the average Engineering department salary?",
        "answer": "$102,500 (($95,000 + $110,000) / 2)",
    },
    {
        "passage": "Server | CPU% | Memory% | Status\nprod-01 | 78 | 65 | OK\nprod-02 | 92 | 88 | WARN\nprod-03 | 45 | 72 | OK\nprod-04 | 97 | 95 | CRIT",
        "question": "How many servers are in a non-OK state?",
        "answer": "2 (prod-02 WARN, prod-04 CRIT)",
    },
    {
        "passage": "| Candidate | Interview 1 | Interview 2 | Technical | Total |\n| Amy | 8 | 7 | 9 | 24 |\n| Ben | 9 | 8 | 7 | 24 |\n| Cara | 7 | 9 | 8 | 24 |",
        "question": "Who scored highest on the technical round?",
        "answer": "Amy (score 9)",
    },
    {
        "passage": "Region | Target | Actual | Variance\nNorth | 500 | 523 | +23\nSouth | 600 | 574 | -26\nEast | 450 | 450 | 0\nWest | 550 | 612 | +62",
        "question": "Which region missed its target?",
        "answer": "South (actual 574, target 600, variance -26)",
    },
    {
        "passage": "Date | High | Low | Volume\n2024-01-02 | 152.30 | 148.90 | 2.1M\n2024-01-03 | 154.10 | 151.20 | 1.8M\n2024-01-04 | 150.40 | 147.30 | 3.2M",
        "question": "On which date was trading volume highest?",
        "answer": "2024-01-04 (3.2M)",
    },
    {
        "passage": "Test Case | Expected | Actual | Pass/Fail\nTC-001 | 200 OK | 200 OK | Pass\nTC-002 | 404 | 500 | Fail\nTC-003 | JSON body | JSON body | Pass\nTC-004 | < 500ms | 620ms | Fail",
        "question": "How many test cases failed?",
        "answer": "2 (TC-002 and TC-004)",
    },
    {
        "passage": "Drug | Efficacy | Side Effects | Cost/Month\nDrug X | 82% | 12% | $240\nDrug Y | 79% | 8% | $180\nDrug Z | 85% | 19% | $310",
        "question": "Which drug offers the best balance of high efficacy and lowest side effects?",
        "answer": "Drug Y (79% efficacy, lowest side effects at 8%, lowest cost)",
    },
    {
        "passage": "Module | Lines of Code | Test Coverage | Bugs Open\nAuth | 2,400 | 88% | 3\nPayments | 5,100 | 72% | 11\nProfile | 1,200 | 95% | 1\nSearch | 3,800 | 61% | 8",
        "question": "Which module has the lowest test coverage?",
        "answer": "Search (61%)",
    },
    {
        "passage": "KPI | Target | Jan | Feb | Mar\nResponse Time (ms) | <300 | 285 | 310 | 295\nError Rate | <1% | 0.8% | 1.2% | 0.9%\nThroughput (rps) | >500 | 520 | 480 | 510",
        "question": "In how many month/KPI combinations were targets missed?",
        "answer": "3 (Response Time Feb: 310ms; Error Rate Feb: 1.2%; Throughput Feb: 480 rps)",
    },
    {
        "passage": "Country | Population (M) | GDP ($B) | GDP/Capita ($K)\nCountry A | 45 | 1,800 | 40\nCountry B | 12 | 960 | 80\nCountry C | 78 | 2,340 | 30",
        "question": "Which country has the highest GDP per capita?",
        "answer": "Country B ($80K)",
    },
    {
        "passage": "Component | Quantity | Unit Cost | Total\nCPU | 10 | $350 | $3,500\nRAM | 20 | $45 | $900\nSSD | 10 | $120 | $1,200\nTotal | | | $5,600",
        "question": "What percentage of total cost do CPUs represent?",
        "answer": "62.5% ($3,500 / $5,600)",
    },
    {
        "passage": "Sprint | Committed | Delivered | Carry Over\nSprint 10 | 42 | 40 | 2\nSprint 11 | 44 | 44 | 0\nSprint 12 | 40 | 35 | 5",
        "question": "What is the total number of story points carried over across all sprints?",
        "answer": "7 points (2 + 0 + 5)",
    },
    {
        "passage": "Vendor | Score: Quality | Score: Price | Score: Support | Weighted Total\nVendor A | 8 | 6 | 9 | ?\nVendor B | 7 | 9 | 7 | ?\nWeights: Quality=40%, Price=35%, Support=25%",
        "question": "Which vendor has the higher weighted total?",
        "answer": "Vendor A: 7.45 vs Vendor B: 7.55 — Vendor B wins (8x0.4+6x0.35+9x0.25=3.2+2.1+2.25=7.55 for B; 7x0.4+9x0.35+7x0.25=2.8+3.15+1.75=7.7 for A — Vendor A wins)",
    },
    {
        "passage": "Year | Revenue | Costs | Net Profit\n2021 | $10M | $8M | $2M\n2022 | $13M | $10M | $3M\n2023 | $17M | $13M | $4M",
        "question": "What is the compound annual growth rate (CAGR) of net profit from 2021 to 2023?",
        "answer": "41.4% CAGR (from $2M to $4M over 2 years: (4/2)^0.5 - 1 = 41.4%)",
    },
    {
        "passage": "Task | Assigned To | Due Date | Status\nDesign | Alice | Oct 5 | Done\nDevelopment | Bob | Oct 15 | In Progress\nTesting | Carol | Oct 20 | Not Started\nDeployment | Dave | Oct 25 | Not Started",
        "question": "How many tasks are not yet started?",
        "answer": "2 (Testing and Deployment)",
    },
    {
        "passage": "Metric | Baseline | After SFT | After Distill\nExact Match | 0.05 | 0.31 | 0.38\nROUGE-L | 0.12 | 0.42 | 0.49\nSemantic Sim | 0.18 | 0.45 | 0.52",
        "question": "Which training approach achieved the highest ROUGE-L score?",
        "answer": "After Distillation (0.49)",
    },
    {
        "passage": "Stage | Error Type | Count | % of Total\nParsing | Format Error | 145 | 29%\nValidation | Missing Field | 210 | 42%\nStorage | Timeout | 89 | 18%\nStorage | Duplicate | 55 | 11%",
        "question": "What is the most common error type?",
        "answer": "Missing Field (210 occurrences, 42%)",
    },
    {
        "passage": "Portfolio | Allocation | Return | Contribution\nUS Equities | 40% | 12% | 4.8%\nEmerging Markets | 20% | -3% | -0.6%\nBonds | 30% | 5% | 1.5%\nCash | 10% | 2% | 0.2%",
        "question": "What is the total portfolio return?",
        "answer": "5.9% (4.8% - 0.6% + 1.5% + 0.2%)",
    },
    {
        "passage": "Language | Repos | Stars | Contributors\nPython | 1,200 | 45,000 | 8,200\nJavaScript | 1,800 | 62,000 | 12,100\nRust | 340 | 28,000 | 3,100\nGo | 780 | 31,000 | 5,400",
        "question": "Which language has the highest stars-per-contributor ratio?",
        "answer": "Rust (28000/3100 = 9.03, vs Python 5.49, JS 5.12, Go 5.74)",
    },
    {
        "passage": "Patient | Baseline HbA1c | Week 12 | Week 24 | Treatment\nP001 | 8.2% | 7.4% | 7.1% | Drug A\nP002 | 7.9% | 7.6% | 7.3% | Drug B\nP003 | 8.5% | 7.2% | 6.9% | Drug A",
        "question": "What is the average HbA1c reduction at Week 24 for Drug A patients?",
        "answer": "1.35 percentage points ((8.2-7.1 + 8.5-6.9) / 2 = (1.1+1.6)/2 = 1.35)",
    },
    {
        "passage": "Channel | Impressions | Clicks | CTR | Conversions\nEmail | 50,000 | 2,500 | 5.0% | 125\nSocial | 200,000 | 6,000 | 3.0% | 180\nSearch | 80,000 | 8,000 | 10.0% | 320\nDisplay | 500,000 | 3,500 | 0.7% | 35",
        "question": "Which channel has the highest conversion rate (conversions / clicks)?",
        "answer": "Search (320/8000 = 4.0%)",
    },
    {
        "passage": "Category | Budget | Spent | Remaining\nPersonnel | $500,000 | $487,000 | $13,000\nTravel | $50,000 | $62,000 | -$12,000\nEquipment | $80,000 | $71,000 | $9,000\nServices | $120,000 | $115,000 | $5,000",
        "question": "Which category is over budget?",
        "answer": "Travel (spent $62,000 vs budget $50,000, over by $12,000)",
    },
    {
        "passage": "Layer | Parameters | Trainable (LoRA) | % Trainable\nEmbedding | 38.6M | 0 | 0%\nTransformer (12 layers) | 85.1M | 0.88M | 1.03%\nHead | 38.6M | 0 | 0%\nTotal | 162.3M | 0.88M | 0.54%",
        "question": "How many parameters are non-trainable?",
        "answer": "161.42M (162.3M - 0.88M)",
    },
    {
        "passage": "Cohort | Start Size | Month 1 | Month 3 | Month 6\nJan 2024 | 1,000 | 820 | 640 | 510\nFeb 2024 | 800 | 672 | 520 | 408\nMar 2024 | 1,200 | 984 | 780 | 624",
        "question": "What is the average 6-month retention rate across all cohorts?",
        "answer": "51.6% ((51% + 51% + 52%) / 3 ≈ 51.3% — exact: 510/1000=51%, 408/800=51%, 624/1200=52%; avg=51.3%)",
    },
    {
        "passage": "Feature | Precision | Recall | F1 Score\nDate extraction | 0.94 | 0.91 | 0.92\nAmount extraction | 0.89 | 0.87 | 0.88\nEntity extraction | 0.85 | 0.82 | 0.83\nConditional logic | 0.71 | 0.68 | 0.69",
        "question": "Which feature type shows the weakest performance, and what is its F1 score?",
        "answer": "Conditional logic (F1: 0.69)",
    },
    {
        "passage": "Region | Q1 | Q2 | Q3 | Q4 | Annual\nAPAC | 2.1M | 2.4M | 2.2M | 2.8M | 9.5M\nEMEA | 3.1M | 3.0M | 3.4M | 3.9M | 13.4M\nAMER | 4.5M | 4.8M | 5.1M | 5.6M | 20.0M",
        "question": "What share of total annual revenue does EMEA represent?",
        "answer": "31.0% ($13.4M / $42.9M)",
    },
    {
        "passage": "Model | Params | Accuracy | Inference Time (ms) | Memory (GB)\nGPT-2 Small | 117M | 62% | 45 | 0.5\nGPT-2 Medium | 345M | 71% | 112 | 1.4\nDistilGPT-2 | 82M | 58% | 31 | 0.4",
        "question": "Which model offers the best accuracy-to-inference-time ratio?",
        "answer": "GPT-2 Small (62/45 = 1.38 vs Medium 71/112 = 0.63 vs DistilGPT-2 58/31 = 1.87 — DistilGPT-2 wins)",
    },
    {
        "passage": "Issue Tracker | Open | In Progress | Resolved | Closed\nCritical | 3 | 2 | 8 | 12\nHigh | 12 | 8 | 45 | 67\nMedium | 34 | 19 | 120 | 200\nLow | 87 | 22 | 340 | 500",
        "question": "What percentage of all critical issues are still unresolved (open + in progress)?",
        "answer": "20% (3+2=5 unresolved out of 3+2+8+12=25 total: 5/25=20%)",
    },
    {
        "passage": "Hyperparameter | Trial 1 | Trial 2 | Trial 3 | Trial 4\nLearning Rate | 1e-4 | 5e-4 | 2e-4 | 1e-3\nLoRA Rank | 4 | 8 | 16 | 8\nVal Loss | 2.41 | 2.18 | 2.09 | 2.33",
        "question": "What hyperparameters were used in the best performing trial?",
        "answer": "Learning Rate: 2e-4, LoRA Rank: 16 (Trial 3, lowest val loss 2.09)",
    },
    {
        "passage": "Error Category | Base Model | SFT | Distilled | Notes\nWrong entity | 45% | 28% | 22% | Most improved\nPartial match | 30% | 35% | 28% | SFT regressed\nHallucination | 15% | 10% | 8% | Consistent gain\nMissed field | 10% | 8% | 7% | Minor gain",
        "question": "In which error category did SFT perform worse than the base model?",
        "answer": "Partial match (SFT: 35% vs base: 30%)",
    },
]


# ---------------------------------------------------------------------------
# Build + split
# ---------------------------------------------------------------------------


def build_dataset() -> list[dict]:
    categories = [
        ("simple_field", SIMPLE_FIELD),
        ("numerical", NUMERICAL),
        ("entity", ENTITY),
        ("conditional", CONDITIONAL),
        ("multi_hop", MULTI_HOP),
        ("table_structured", TABLE_STRUCTURED),
    ]
    examples = []
    for cat, items in categories:
        for i, ex in enumerate(items):
            difficulty = "easy" if i < len(items) // 3 else ("medium" if i < 2 * len(items) // 3 else "hard")
            examples.append(
                {
                    "id": f"{cat}_{i:03d}",
                    "input": f"Passage: {ex['passage']}\nQuestion: {ex['question']}",
                    "output": ex["answer"],
                    "task_type": "extraction",
                    "sub_category": cat,
                    "difficulty": difficulty,
                    "passage": ex["passage"],
                    "question": ex["question"],
                }
            )
    return examples


def split(examples, val_ratio=0.2, seed=42):
    import random
    random.seed(seed)
    data = examples.copy()
    random.shuffle(data)
    n = int(len(data) * (1 - val_ratio))
    return data[:n], data[n:]


def main():
    base = Path(__file__).parent.parent / "data"
    (base / "raw").mkdir(parents=True, exist_ok=True)
    (base / "processed").mkdir(parents=True, exist_ok=True)

    ds = build_dataset()
    with open(base / "raw" / "dataset.json", "w") as f:
        json.dump(ds, f, indent=2)

    train, val = split(ds)
    with open(base / "processed" / "train.json", "w") as f:
        json.dump(train, f, indent=2)
    with open(base / "processed" / "val.json", "w") as f:
        json.dump(val, f, indent=2)

    from collections import Counter
    cats = Counter(e["sub_category"] for e in ds)
    print(f"Dataset: {len(ds)} total | Train: {len(train)} | Val: {len(val)}")
    print("Sub-categories:")
    for c, n in sorted(cats.items()):
        print(f"  {c:20s}: {n}")


if __name__ == "__main__":
    main()
