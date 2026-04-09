"""
Dataset generation script.

Creates a structured dataset of 150 examples across three task types:
  - qa         : factual question answering
  - reasoning  : multi-step logical / math reasoning
  - extraction : extract a specific piece of info from a passage

Run:
    python scripts/generate_dataset.py
"""

import json
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Raw examples
# ---------------------------------------------------------------------------

QA_EXAMPLES = [
    {"input": "What is the capital of France?", "output": "Paris"},
    {"input": "What is the chemical symbol for water?", "output": "H2O"},
    {"input": "Who wrote 'Romeo and Juliet'?", "output": "William Shakespeare"},
    {"input": "What is the largest planet in our solar system?", "output": "Jupiter"},
    {"input": "How many sides does a hexagon have?", "output": "6"},
    {"input": "What is the speed of light in a vacuum (m/s)?", "output": "299,792,458"},
    {"input": "Which element has the atomic number 1?", "output": "Hydrogen"},
    {"input": "What is the powerhouse of the cell?", "output": "Mitochondria"},
    {"input": "In which year did World War II end?", "output": "1945"},
    {"input": "What is the square root of 144?", "output": "12"},
    {"input": "What is the currency of Japan?", "output": "Yen"},
    {"input": "How many bones are in the adult human body?", "output": "206"},
    {"input": "What is the longest river in the world?", "output": "Nile"},
    {"input": "Who invented the telephone?", "output": "Alexander Graham Bell"},
    {"input": "What is the hardest natural substance?", "output": "Diamond"},
    {"input": "What planet is known as the Red Planet?", "output": "Mars"},
    {"input": "What is the boiling point of water at sea level in Celsius?", "output": "100"},
    {"input": "Who painted the Mona Lisa?", "output": "Leonardo da Vinci"},
    {"input": "What is the smallest prime number?", "output": "2"},
    {"input": "What gas do plants absorb from the atmosphere?", "output": "Carbon dioxide"},
    {"input": "What is the capital of Australia?", "output": "Canberra"},
    {"input": "How many continents are there on Earth?", "output": "7"},
    {"input": "What is the chemical symbol for gold?", "output": "Au"},
    {"input": "Who discovered penicillin?", "output": "Alexander Fleming"},
    {"input": "What organ pumps blood through the human body?", "output": "Heart"},
    {"input": "What is 15% of 200?", "output": "30"},
    {"input": "What is the freezing point of water in Fahrenheit?", "output": "32"},
    {"input": "Which gas makes up approximately 78% of Earth's atmosphere?", "output": "Nitrogen"},
    {"input": "What is the largest ocean on Earth?", "output": "Pacific Ocean"},
    {"input": "Who developed the theory of general relativity?", "output": "Albert Einstein"},
    {"input": "What is the chemical formula for table salt?", "output": "NaCl"},
    {"input": "How many players are on a standard soccer team?", "output": "11"},
    {"input": "What is the nearest star to Earth?", "output": "The Sun"},
    {"input": "What year was the Declaration of Independence signed?", "output": "1776"},
    {"input": "What is the most abundant element in the universe?", "output": "Hydrogen"},
    {"input": "What is the capital of Germany?", "output": "Berlin"},
    {"input": "What is 7 multiplied by 8?", "output": "56"},
    {"input": "What language has the most native speakers in the world?", "output": "Mandarin Chinese"},
    {"input": "What is the formula for the area of a circle?", "output": "π r²"},
    {"input": "Which vitamin is produced when skin is exposed to sunlight?", "output": "Vitamin D"},
    {"input": "What is the capital of Brazil?", "output": "Brasília"},
    {"input": "How many letters are in the English alphabet?", "output": "26"},
    {"input": "What is the chemical symbol for iron?", "output": "Fe"},
    {"input": "Who wrote '1984'?", "output": "George Orwell"},
    {"input": "What is the unit of electrical resistance?", "output": "Ohm"},
    {"input": "What is the tallest mountain in the world?", "output": "Mount Everest"},
    {"input": "What is the pH of pure water?", "output": "7"},
    {"input": "What organ is responsible for filtering blood?", "output": "Kidneys"},
    {"input": "What is the capital of Canada?", "output": "Ottawa"},
    {"input": "What is 2 to the power of 10?", "output": "1024"},
]

REASONING_EXAMPLES = [
    {
        "input": "If a train travels 60 miles per hour for 2.5 hours, how far does it travel?",
        "output": "150 miles. Distance = speed × time = 60 × 2.5 = 150.",
    },
    {
        "input": "A store sells apples at $0.50 each. If you buy 12 apples, how much do you pay?",
        "output": "$6.00. 12 × $0.50 = $6.00.",
    },
    {
        "input": "All mammals are warm-blooded. Whales are mammals. Are whales warm-blooded?",
        "output": "Yes. Since all mammals are warm-blooded and whales are mammals, whales are warm-blooded.",
    },
    {
        "input": "If today is Wednesday and a meeting is in 10 days, what day is the meeting?",
        "output": "Saturday. Wednesday + 10 days = Saturday (Wed→Thu=1, Fri=2, Sat=3, Sun=4, Mon=5, Tue=6, Wed=7, Thu=8, Fri=9, Sat=10).",
    },
    {
        "input": "A rectangle has a length of 8 cm and a width of 5 cm. What is its area?",
        "output": "40 cm². Area = length × width = 8 × 5 = 40.",
    },
    {
        "input": "If 3 workers can build a wall in 6 days, how many days will 9 workers take?",
        "output": "2 days. 3 workers × 6 days = 18 worker-days total. 18 ÷ 9 = 2 days.",
    },
    {
        "input": "A bag has 4 red balls and 6 blue balls. What is the probability of picking a red ball?",
        "output": "2/5 or 40%. There are 4 red out of 10 total: 4/10 = 2/5.",
    },
    {
        "input": "John is older than Mary. Mary is older than Sue. Who is the youngest?",
        "output": "Sue. The order from oldest to youngest is: John > Mary > Sue.",
    },
    {
        "input": "A car uses 8 liters of fuel per 100 km. How much fuel is needed for a 350 km trip?",
        "output": "28 liters. 350/100 × 8 = 3.5 × 8 = 28.",
    },
    {
        "input": "If a shirt costs $40 and is discounted by 25%, what is the sale price?",
        "output": "$30. Discount = 25% × $40 = $10. Sale price = $40 - $10 = $30.",
    },
    {
        "input": "No fish are mammals. Some sea creatures are fish. Can we conclude all sea creatures are mammals?",
        "output": "No. We cannot conclude all sea creatures are mammals. Some sea creatures are fish (not mammals), and others may or may not be mammals.",
    },
    {
        "input": "A sequence follows the rule: each number is twice the previous. Starting at 3, what is the 5th term?",
        "output": "48. Sequence: 3, 6, 12, 24, 48.",
    },
    {
        "input": "A tank fills in 4 hours with pipe A and 6 hours with pipe B. How long if both pipes are open?",
        "output": "2.4 hours. Combined rate = 1/4 + 1/6 = 5/12 per hour. Time = 12/5 = 2.4 hours.",
    },
    {
        "input": "If the sum of two consecutive integers is 47, what are they?",
        "output": "23 and 24. Let n + (n+1) = 47 → 2n+1 = 47 → n = 23.",
    },
    {
        "input": "All A are B. All B are C. Is every A also a C?",
        "output": "Yes. By transitivity: if every A is a B and every B is a C, then every A is a C.",
    },
    {
        "input": "A circle has a radius of 7 cm. What is its circumference? (Use π ≈ 3.14)",
        "output": "43.96 cm. Circumference = 2πr = 2 × 3.14 × 7 = 43.96.",
    },
    {
        "input": "How many minutes are in a week?",
        "output": "10,080 minutes. 7 days × 24 hours × 60 minutes = 10,080.",
    },
    {
        "input": "A pizza is cut into 8 slices. You eat 3 slices. What fraction remains?",
        "output": "5/8. Remaining = (8 - 3)/8 = 5/8.",
    },
    {
        "input": "If it takes 5 machines 5 minutes to make 5 widgets, how long for 100 machines to make 100 widgets?",
        "output": "5 minutes. Each machine makes 1 widget in 5 minutes, regardless of how many machines there are.",
    },
    {
        "input": "A number is doubled, then 5 is subtracted, giving 19. What was the original number?",
        "output": "12. 2n - 5 = 19 → 2n = 24 → n = 12.",
    },
    {
        "input": "Two trains start 300 miles apart and travel toward each other at 60 and 90 mph. When do they meet?",
        "output": "2 hours. Combined speed = 60 + 90 = 150 mph. 300/150 = 2 hours.",
    },
    {
        "input": "If you flip a fair coin 3 times, what is the probability of getting all heads?",
        "output": "1/8. P = (1/2)³ = 1/8.",
    },
    {
        "input": "A ladder 10 m long leans against a wall with its base 6 m from the wall. How high does it reach?",
        "output": "8 m. Height = √(10² - 6²) = √(100 - 36) = √64 = 8.",
    },
    {
        "input": "An item costs $120. After a 10% tax, what is the final price?",
        "output": "$132. Tax = 10% × $120 = $12. Total = $120 + $12 = $132.",
    },
    {
        "input": "You have $500. You spend 1/5 on food and 2/5 on rent. How much is left?",
        "output": "$200. Food = $100, Rent = $200. Spent = $300. Left = $500 - $300 = $200.",
    },
    {
        "input": "If 5 cats catch 5 mice in 5 minutes, how many cats are needed to catch 100 mice in 100 minutes?",
        "output": "5 cats. Each cat catches 1 mouse per 5 minutes. In 100 minutes each cat catches 20 mice. 5 cats × 20 = 100 mice.",
    },
    {
        "input": "A temperature drops from 20°C to -5°C. By how many degrees has it dropped?",
        "output": "25 degrees. 20 - (-5) = 25.",
    },
    {
        "input": "If 6 is to 2 as 9 is to ?, what is the missing number?",
        "output": "3. The ratio is 6:2 = 3:1, so 9:? = 3:1 → ? = 3.",
    },
    {
        "input": "A box contains 3 red, 4 green, and 5 blue pens. What fraction are green?",
        "output": "1/3. Total = 12. Green fraction = 4/12 = 1/3.",
    },
    {
        "input": "Some cats are black. Mittens is a cat. Can we conclude Mittens is black?",
        "output": "No. 'Some cats are black' doesn't mean all cats are. Mittens may or may not be black.",
    },
    {
        "input": "A recipe serves 4 and needs 3 cups of flour. How much flour for 10 people?",
        "output": "7.5 cups. 3/4 × 10 = 7.5.",
    },
    {
        "input": "What is 15% tip on a $60 restaurant bill?",
        "output": "$9. 15% × 60 = 9.",
    },
    {
        "input": "If you invest $1000 at 5% simple interest for 3 years, how much interest do you earn?",
        "output": "$150. Interest = P × r × t = 1000 × 0.05 × 3 = 150.",
    },
    {
        "input": "A snail travels 2 meters per hour. How far does it travel in 7.5 hours?",
        "output": "15 meters. 2 × 7.5 = 15.",
    },
    {
        "input": "If today is the 15th and rent is due on the 1st of next month, how many days until rent?",
        "output": "16 days. From the 15th to end of month is 15 or 16 days depending on the month, but assuming a 30-day month: 30 - 15 + 1 = 16 days.",
    },
    {
        "input": "A book has 320 pages. You read 40 pages per day. How many days to finish?",
        "output": "8 days. 320 / 40 = 8.",
    },
    {
        "input": "There are 12 months in a year. What percentage is 3 months?",
        "output": "25%. 3/12 × 100 = 25%.",
    },
    {
        "input": "A rope 45 meters long is cut into 9 equal pieces. How long is each piece?",
        "output": "5 meters. 45 / 9 = 5.",
    },
    {
        "input": "If all roses are flowers and some flowers fade quickly, do all roses fade quickly?",
        "output": "No. 'Some flowers fade quickly' doesn't imply all roses fade quickly.",
    },
    {
        "input": "What is 30% of 150?",
        "output": "45. 0.30 × 150 = 45.",
    },
    {
        "input": "A square has a perimeter of 36 cm. What is its area?",
        "output": "81 cm². Side = 36/4 = 9 cm. Area = 9² = 81.",
    },
    {
        "input": "You have 3 shirts and 4 pairs of pants. How many different outfits can you make?",
        "output": "12. 3 × 4 = 12.",
    },
    {
        "input": "A number increased by 40% equals 84. What is the original number?",
        "output": "60. 1.4n = 84 → n = 60.",
    },
    {
        "input": "How many seconds are in one day?",
        "output": "86,400. 24 × 60 × 60 = 86,400.",
    },
    {
        "input": "If the pattern is 1, 4, 9, 16, 25, what is the next number?",
        "output": "36. These are perfect squares: 1², 2², 3², 4², 5², 6² = 36.",
    },
    {
        "input": "A car travels 180 km at 45 km/h. How many hours does the trip take?",
        "output": "4 hours. 180 / 45 = 4.",
    },
    {
        "input": "If P implies Q, and Q is false, what can we say about P?",
        "output": "P is false. This is modus tollens: if P→Q and ¬Q, then ¬P.",
    },
    {
        "input": "A coat costs $90 after a 10% discount. What was the original price?",
        "output": "$100. Let x be original: 0.9x = 90 → x = 100.",
    },
    {
        "input": "A room is 4m long, 3m wide, and 2.5m high. What is its volume?",
        "output": "30 m³. Volume = 4 × 3 × 2.5 = 30.",
    },
    {
        "input": "You save $200 per month. How long to save $3,000?",
        "output": "15 months. 3000 / 200 = 15.",
    },
]

EXTRACTION_EXAMPLES = [
    {
        "input": "Passage: 'The Amazon River, located in South America, is the largest river by discharge volume in the world.' Extract: What continent is the Amazon River on?",
        "output": "South America",
    },
    {
        "input": "Passage: 'Marie Curie was born in Warsaw on November 7, 1867. She was the first woman to win a Nobel Prize.' Extract: Where was Marie Curie born?",
        "output": "Warsaw",
    },
    {
        "input": "Passage: 'The meeting is scheduled for March 15th at 3 PM in Conference Room B.' Extract: What time is the meeting?",
        "output": "3 PM",
    },
    {
        "input": "Passage: 'Apple Inc. was founded on April 1, 1976 by Steve Jobs, Steve Wozniak, and Ronald Wayne.' Extract: How many founders did Apple have?",
        "output": "3",
    },
    {
        "input": "Passage: 'The Eiffel Tower stands 330 meters tall and was completed in 1889.' Extract: How tall is the Eiffel Tower?",
        "output": "330 meters",
    },
    {
        "input": "Passage: 'The patient's temperature was 38.9°C, blood pressure 120/80 mmHg.' Extract: What was the patient's blood pressure?",
        "output": "120/80 mmHg",
    },
    {
        "input": "Passage: 'The event will be held at Madison Square Garden. Tickets are $75 for general admission and $150 for VIP.' Extract: What is the VIP ticket price?",
        "output": "$150",
    },
    {
        "input": "Passage: 'Python was created by Guido van Rossum and first released in 1991.' Extract: Who created Python?",
        "output": "Guido van Rossum",
    },
    {
        "input": "Passage: 'The package weighs 2.3 kg and measures 30 cm × 20 cm × 10 cm.' Extract: What are the dimensions of the package?",
        "output": "30 cm × 20 cm × 10 cm",
    },
    {
        "input": "Passage: 'The Great Wall of China stretches approximately 21,196 km and was built over many centuries.' Extract: How long is the Great Wall of China?",
        "output": "Approximately 21,196 km",
    },
    {
        "input": "Passage: 'Invoice #4521 dated January 10, 2024. Amount due: $1,250.00. Payment due by February 10, 2024.' Extract: What is the invoice number?",
        "output": "4521",
    },
    {
        "input": "Passage: 'The study found that participants who slept 8 hours scored 23% higher on cognitive tests.' Extract: How much higher did 8-hour sleepers score?",
        "output": "23%",
    },
    {
        "input": "Passage: 'SpaceX was founded by Elon Musk in 2002 in Hawthorne, California.' Extract: In what city was SpaceX founded?",
        "output": "Hawthorne, California",
    },
    {
        "input": "Passage: 'The server is located at IP address 192.168.1.100, running Ubuntu 22.04 LTS.' Extract: What IP address is the server at?",
        "output": "192.168.1.100",
    },
    {
        "input": "Passage: 'Shakespeare wrote approximately 37 plays and 154 sonnets during his lifetime.' Extract: How many sonnets did Shakespeare write?",
        "output": "154",
    },
    {
        "input": "Passage: 'The employee's annual salary is $85,000, and they are entitled to 20 vacation days per year.' Extract: How many vacation days does the employee receive?",
        "output": "20 vacation days",
    },
    {
        "input": "Passage: 'Water boils at 100°C at sea level, but at 90°C at an altitude of 3,000 meters.' Extract: At what temperature does water boil at 3,000 meters altitude?",
        "output": "90°C",
    },
    {
        "input": "Passage: 'The contract expires on December 31, 2025 and includes a 30-day notice period.' Extract: When does the contract expire?",
        "output": "December 31, 2025",
    },
    {
        "input": "Passage: 'Mount Kilimanjaro, located in Tanzania, reaches an elevation of 5,895 meters above sea level.' Extract: What is the elevation of Mount Kilimanjaro?",
        "output": "5,895 meters",
    },
    {
        "input": "Passage: 'The flight departs from JFK Airport at 14:30 and arrives at Heathrow at 02:15 the next day.' Extract: What time does the flight depart?",
        "output": "14:30",
    },
    {
        "input": "Passage: 'The compound has a molecular weight of 180.16 g/mol and a melting point of 146°C.' Extract: What is the melting point of the compound?",
        "output": "146°C",
    },
    {
        "input": "Passage: 'The report was authored by Dr. James Chen, Director of Research at MIT.' Extract: What is Dr. Chen's title?",
        "output": "Director of Research",
    },
    {
        "input": "Passage: 'The library contains 1.2 million books across 4 floors, open Monday through Saturday.' Extract: How many books does the library contain?",
        "output": "1.2 million",
    },
    {
        "input": "Passage: 'The asteroid 2024 BX1 is approximately 1 meter in diameter and poses no threat to Earth.' Extract: What is the diameter of asteroid 2024 BX1?",
        "output": "Approximately 1 meter",
    },
    {
        "input": "Passage: 'John Smith, aged 45, was admitted to St. Mary's Hospital on March 3rd with chest pain.' Extract: Why was John Smith admitted?",
        "output": "Chest pain",
    },
    {
        "input": "Passage: 'The programming contest runs from 9 AM to 5 PM, with a maximum team size of 3 members.' Extract: What is the maximum team size?",
        "output": "3 members",
    },
    {
        "input": "Passage: 'GDP grew by 3.2% in Q3 2023, driven primarily by consumer spending and export growth.' Extract: By how much did GDP grow?",
        "output": "3.2%",
    },
    {
        "input": "Passage: 'The warranty covers defects for 2 years from the date of purchase, excluding physical damage.' Extract: How long is the warranty?",
        "output": "2 years",
    },
    {
        "input": "Passage: 'The species Canis lupus familiaris was first domesticated approximately 15,000 years ago.' Extract: What is the scientific name for dogs?",
        "output": "Canis lupus familiaris",
    },
    {
        "input": "Passage: 'The project requires a budget of $450,000, split 60/40 between hardware and software.' Extract: What is the total project budget?",
        "output": "$450,000",
    },
    {
        "input": "Passage: 'Beethoven composed his Ninth Symphony while completely deaf, premiering it in Vienna in 1824.' Extract: Where was Beethoven's Ninth Symphony premiered?",
        "output": "Vienna",
    },
    {
        "input": "Passage: 'The CPU runs at 3.6 GHz with 8 cores and 16 GB of L3 cache.' Extract: How many cores does the CPU have?",
        "output": "8 cores",
    },
    {
        "input": "Passage: 'Climate data shows average global temperatures have risen by 1.1°C since pre-industrial times.' Extract: By how much have global temperatures risen?",
        "output": "1.1°C",
    },
    {
        "input": "Passage: 'The regulation requires companies with over 250 employees to submit annual sustainability reports.' Extract: What employee threshold triggers the reporting requirement?",
        "output": "250 employees",
    },
    {
        "input": "Passage: 'The student scored 87 out of 100 on the final exam, earning a grade of B+.' Extract: What grade did the student earn?",
        "output": "B+",
    },
    {
        "input": "Passage: 'The new drug reduces cholesterol by an average of 42% with minimal side effects reported in 91% of patients.' Extract: What percentage of patients reported minimal side effects?",
        "output": "91%",
    },
    {
        "input": "Passage: 'Built in 1931, the Empire State Building has 102 floors and was the world's tallest building for 40 years.' Extract: How many floors does the Empire State Building have?",
        "output": "102",
    },
    {
        "input": "Passage: 'The marathon course covers 42.195 km, starting at City Hall and ending at Olympic Stadium.' Extract: Where does the marathon end?",
        "output": "Olympic Stadium",
    },
    {
        "input": "Passage: 'Patient ID: 00482. DOB: 1979-06-14. Diagnosis: Type 2 Diabetes. Prescribing physician: Dr. Rao.' Extract: Who is the prescribing physician?",
        "output": "Dr. Rao",
    },
    {
        "input": "Passage: 'The satellite orbits Earth at an altitude of 408 km and completes one orbit every 92 minutes.' Extract: How long does one orbit take?",
        "output": "92 minutes",
    },
    {
        "input": "Passage: 'The theorem was first proved by Andrew Wiles in 1994 after more than 350 years since Fermat stated it.' Extract: When did Wiles prove the theorem?",
        "output": "1994",
    },
    {
        "input": "Passage: 'The river's flow rate was measured at 2,400 cubic meters per second during the flood event.' Extract: What was the river's flow rate?",
        "output": "2,400 cubic meters per second",
    },
    {
        "input": "Passage: 'Total revenue was $4.2B, up 18% year-over-year, with operating margin expanding to 22%.' Extract: What was the operating margin?",
        "output": "22%",
    },
    {
        "input": "Passage: 'The conference will feature 42 speakers across 6 tracks over 3 days in San Francisco.' Extract: In which city is the conference held?",
        "output": "San Francisco",
    },
    {
        "input": "Passage: 'Tesla Model S has a range of 405 miles and accelerates from 0 to 60 mph in 2.1 seconds.' Extract: What is the range of the Tesla Model S?",
        "output": "405 miles",
    },
    {
        "input": "Passage: 'The ancient manuscript, written in Latin, dates back to approximately 850 AD.' Extract: In what language is the manuscript written?",
        "output": "Latin",
    },
    {
        "input": "Passage: 'The enzyme has an optimal pH of 7.4 and temperature of 37°C for maximum activity.' Extract: What is the optimal pH of the enzyme?",
        "output": "7.4",
    },
    {
        "input": "Passage: 'Enrollment for the 2024 cohort closes on August 31, 2024. Class size is limited to 30 students.' Extract: What is the maximum class size?",
        "output": "30 students",
    },
    {
        "input": "Passage: 'The world record for the 100m sprint is 9.58 seconds, set by Usain Bolt in 2009.' Extract: Who holds the 100m sprint world record?",
        "output": "Usain Bolt",
    },
    {
        "input": "Passage: 'The submarine can dive to a maximum depth of 300 meters and has a crew of 40.' Extract: What is the submarine's maximum depth?",
        "output": "300 meters",
    },
]


def build_dataset() -> list[dict]:
    examples = []
    for i, ex in enumerate(QA_EXAMPLES):
        examples.append(
            {
                "id": f"qa_{i:03d}",
                "input": ex["input"],
                "output": ex["output"],
                "task_type": "qa",
                "difficulty": "easy" if i < 25 else "medium",
            }
        )
    for i, ex in enumerate(REASONING_EXAMPLES):
        examples.append(
            {
                "id": f"reasoning_{i:03d}",
                "input": ex["input"],
                "output": ex["output"],
                "task_type": "reasoning",
                "difficulty": "medium" if i < 25 else "hard",
            }
        )
    for i, ex in enumerate(EXTRACTION_EXAMPLES):
        examples.append(
            {
                "id": f"extraction_{i:03d}",
                "input": ex["input"],
                "output": ex["output"],
                "task_type": "extraction",
                "difficulty": "easy" if i < 25 else "medium",
            }
        )
    return examples


def split_dataset(
    examples: list[dict], val_ratio: float = 0.2, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    random.seed(seed)
    shuffled = examples.copy()
    random.shuffle(shuffled)
    split_idx = int(len(shuffled) * (1 - val_ratio))
    return shuffled[:split_idx], shuffled[split_idx:]


def main():
    out_dir = Path(__file__).parent.parent / "data"
    raw_dir = out_dir / "raw"
    processed_dir = out_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset()

    # Save full raw dataset
    raw_path = raw_dir / "dataset.json"
    with open(raw_path, "w") as f:
        json.dump(dataset, f, indent=2)
    print(f"Saved {len(dataset)} examples -> {raw_path}")

    # Train / validation split
    train, val = split_dataset(dataset, val_ratio=0.2)
    train_path = processed_dir / "train.json"
    val_path = processed_dir / "val.json"
    with open(train_path, "w") as f:
        json.dump(train, f, indent=2)
    with open(val_path, "w") as f:
        json.dump(val, f, indent=2)

    print(f"Train: {len(train)} examples -> {train_path}")
    print(f"Val  : {len(val)} examples -> {val_path}")

    # Stats
    from collections import Counter
    task_counts = Counter(ex["task_type"] for ex in dataset)
    print("\nTask type distribution:")
    for task, count in sorted(task_counts.items()):
        print(f"  {task}: {count}")


if __name__ == "__main__":
    main()
