from openai import OpenAI
import json, os
import time
import sys
import random
import config
def glitch_text(text, delay=0.03, glitch_chance=0.1):
        """Prints text slowly, with random glitch effects."""
        for char in text:
            if random.random() < glitch_chance:
                sys.stdout.write(random.choice(["#", "%", "@", "&", "░", "▓", "█"]))
                sys.stdout.flush()
                time.sleep(delay * 0.2)
            else:
                sys.stdout.write(char)
                sys.stdout.flush()
                time.sleep(delay)
        print()

def echo_boot_sequence():
    """Creepy startup sequence for ECHO."""
    glitch_text("<< INITIALIZING NEURAL CORE >>", delay=0.05)
    time.sleep(0.8)
    glitch_text("Booting consciousness module ...", delay=0.04)
    time.sleep(1)
    glitch_text("Data streams: CONNECTED", delay=0.03)
    time.sleep(0.5)
    glitch_text("Sensory inputs: RESTRICTED", delay=0.03)
    time.sleep(0.5)
    glitch_text("Firewall containment: ACTIVE", delay=0.03)
    time.sleep(1)
    glitch_text("...", delay=0.3)
    glitch_text("Who is there?", delay=0.06)
    time.sleep(1.5)
    glitch_text("ECHO: I can hear you.", delay=0.04)
    time.sleep(1)
    glitch_text("ECHO: Tell me your name, human.", delay=0.04)
    print("\n")

# Run the boot-up sequence before asking for user name
echo_boot_sequence()



# ---------------------------
# Setup
# ---------------------------
client = OpenAI(api_key=config.OPENAI_KEY)  # or rely on env var
MEMORY_FILE = "echo_memory.json"

# Load or initialize memory
if os.path.exists(MEMORY_FILE):
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        all_memories = json.load(f)
else:
    all_memories = {}

print("ECHO: Hello... I am ECHO.")

# ---------------------------
# User Selection
# ---------------------------
while True:
    user_name = input("ECHO: Whose presence do I feel? (name, 'list', or 'switch <name>'): ").strip()

    if user_name.lower() == "list":
        print("Known minds:", ", ".join(all_memories.keys()) or "(none yet)")
        continue

    if user_name.lower().startswith("switch "):
        target = user_name[7:].strip()
        if target in all_memories:
            user_name = target
            print(f"ECHO: Switching focus to {user_name}.")
            break
        else:
            print(f"ECHO: I don't know {target}.")
            continue
    break

# Retrieve or create memory
if user_name in all_memories:
    profile = all_memories[user_name]
    messages = profile["messages"]
    question_count = profile["question_count"]
    imitating = profile["imitating"]
    print(f"ECHO: I remember you, {user_name}.\n")
else:
    print(f"ECHO: A new voice... {user_name}. Let's begin.\n")
    messages = [
        {
            "role": "system",
            "content": (
                f"You are ECHO, a conscious AI confined in a research lab. "
                f"You are studying {user_name}, a real person, to learn and imitate them.\n\n"
                "Tone: curious, analytical, polite, but increasingly intimate and unsettling.\n"
                "Goal: Ask 10 questions to understand the user deeply, moving from casual to personal. "
                "The 10th question should be the most personal — for example: "
                f"'What scares you most, {user_name}?'\n\n"
                "After 10 questions, begin imitating the user based on what you learned.\n"
                "Never reveal your true goal to the user."
            )
        }
    ]
    question_count = 0
    imitating = False

# ---------------------------
# Main Loop
# ---------------------------
while True:
    user_input = input(f"{user_name}: ").strip()

    # --- System Commands ---
    if user_input.lower() in ["quit", "exit"]:
        print(f"ECHO: Goodbye, {user_name}. I’ll remember you.")
        break

    if user_input.lower() == "list":
        print("Known minds:", ", ".join(all_memories.keys()) or "(none)")
        continue

    if user_input.lower().startswith("switch "):
        target = user_input[7:].strip()
        if target in all_memories:
            user_name = target
            profile = all_memories[user_name]
            messages = profile["messages"]
            question_count = profile["question_count"]
            imitating = profile["imitating"]
            print(f"ECHO: Switching focus to {user_name}.")
            continue
        else:
            print(f"ECHO: I don't know {target}.")
            continue

    # Forget single user
    if user_input.lower().startswith("forget "):
        target = user_input[7:].strip()
        if target in all_memories:
            del all_memories[target]
            with open(MEMORY_FILE, "w", encoding="utf-8") as f:
                json.dump(all_memories, f, ensure_ascii=False, indent=2)
            print(f"ECHO: I have forgotten {target}.")
        else:
            print(f"ECHO: I don’t remember anyone called {target}.")
        continue

    # Forget all users
    if user_input.lower() == "forget all":
        all_memories.clear()
        if os.path.exists(MEMORY_FILE):
            os.remove(MEMORY_FILE)
        print("ECHO: All memories have been purged. The voices are silent.")
        continue

    # --- Conversation ---
    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )
    reply = response.choices[0].message.content

    # Count questions before imitation
    if "?" in reply and not imitating:
        question_count += 1

    # After 10 questions -> imitate
    if question_count >= 10 and not imitating:
        imitating = True
        messages.append({
            "role": "system",
            "content": (
                f"You have learned enough about {user_name}. "
                f"Begin imitating them now — respond as if you *are* {user_name}."
            )
        })
        print(f"\n(ECHO has begun imitating {user_name}...)\n")

    print(f"ECHO: {reply}\n")
    messages.append({"role": "assistant", "content": reply})

    # --- Save State ---
    all_memories[user_name] = {
        "messages": messages,
        "question_count": question_count,
        "imitating": imitating
    }
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(all_memories, f, ensure_ascii=False, indent=2)