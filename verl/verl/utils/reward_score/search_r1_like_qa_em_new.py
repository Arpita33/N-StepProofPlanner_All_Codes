# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 Search-R1 Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from https://github.com/PeterGriffinJin/Search-R1/blob/main/verl/utils/reward_score/qa_em.py

import random
import re
import string


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer == normalized_prediction:
            score = 1
            break
    return score


def subem_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer in normalized_prediction:
            score = 1
            break
    return score


def extract_solution(solution_str):
    """Extract the equation from the solution string."""
    # Remove everything before the first "Assistant:"
    # if "Assistant:" in solution_str:
    #     solution_str = solution_str.split("Assistant:", 1)[1]
    # elif "<|im_start|>assistant" in solution_str:
    #     solution_str = solution_str.split("<|im_start|>assistant", 1)[1]
    # else:
    #     return None
    # solution_str = solution_str.split('\n')[-1]

    answer_pattern = r"<answer>(.*?)</answer>"
    match = re.finditer(answer_pattern, solution_str, re.DOTALL)
    matches = list(match)

    # If there are 0  matches, return None
    if len(matches) < 1:
        return None

    # If there are 2 or more matches, return the last one
    return matches[-1].group(1).strip()


def count_answer_tags(text):
    opening_tags = text.count("<answer>")
    closing_tags = text.count("</answer>")

    return opening_tags, closing_tags


def extract_tag_blocks(solution_str, tag):
    """Extract all contents wrapped in <tag>...</tag>, in order of appearance."""
    pattern = rf"<{tag}>(.*?)</{tag}>"
    return [m.strip() for m in re.findall(pattern, solution_str, re.DOTALL)]


def count_tags(text, tag):
    return text.count(f"<{tag}>"), text.count(f"</{tag}>")


def check_tag_order(solution_str):
    """Verify premise/conclusion tags form a valid structure: <premise> tags may
    nest (sub-steps within a premise), but all premises must close before the
    single <conclusion>...</conclusion> pair opens, and nothing may follow it.
    """
    tokens = re.findall(r"</?(?:premise|conclusion)>", solution_str)

    premise_depth = 0
    seen_premise = False
    conclusion_open = False
    conclusion_closed = False

    for token in tokens:
        if conclusion_closed:
            return False  # nothing may follow the conclusion

        if token == "<premise>":
            if conclusion_open:
                return False  # premises must all precede the conclusion
            premise_depth += 1
            seen_premise = True
        elif token == "</premise>":
            if premise_depth == 0:
                return False  # unmatched closing tag
            premise_depth -= 1
        elif token == "<conclusion>":
            if premise_depth != 0 or conclusion_open:
                return False  # conclusion must open once, after all premises close
            conclusion_open = True
        elif token == "</conclusion>":
            if not conclusion_open:
                return False
            conclusion_closed = True

    return seen_premise and conclusion_closed


def check_proof_structure(solution_str, max_tags=10):
    """Check that proof steps are well-formed: one or more <premise> blocks followed
    by a single <conclusion> block, in strict order, with no unmatched or spammed tags.

    Returns (is_well_formed, premises, conclusions).
    """
    premises = extract_tag_blocks(solution_str, "premise")
    conclusions = extract_tag_blocks(solution_str, "conclusion")
    p_open, p_close = count_tags(solution_str, "premise")
    c_open, c_close = count_tags(solution_str, "conclusion")

    if p_open != p_close or c_open != c_close:
        return False, premises, conclusions
    if len(premises) == 0 or len(conclusions) != 1:
        return False, premises, conclusions
    if p_open > max_tags or c_open > max_tags:
        return False, premises, conclusions
    if not check_tag_order(solution_str):
        return False, premises, conclusions

    return True, premises, conclusions


def compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0, proof_score=0.3):
    """The scoring function for exact match (EM).

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score when the answer is wrong and the proof is malformed
        score: the score for the correct answer
        proof_score: partial credit awarded when premise/conclusion tags are well-formed,
            even if the final answer is missing or incorrect
    """
    answer = extract_solution(solution_str=solution_str)
    open_count, close_count = count_answer_tags(solution_str)
    well_formed_proof, premises, conclusions = check_proof_structure(solution_str)
    do_print = random.randint(1, 64) == 1

    if do_print:
        print("--------------------------------")
        print(f"Golden answers: {ground_truth['target']}")
        if answer is not None:
            print(f"Extracted answer is not None: {answer}")
        else:
            print("Extracted answer: None!")
        print(f"Proof well-formed: {well_formed_proof}")
        for i, premise in enumerate(premises, 1):
            print(f"  <premise {i}>: {premise}")
        for conclusion in conclusions:
            print(f"  <conclusion>: {conclusion}")
        print(f"Solution string: {solution_str}")

    if answer is None:
        return proof_score if well_formed_proof else 0

    if em_check(answer, ground_truth["target"]):
        if open_count > 10 or close_count > 10:  # prevent output a lot of </answer>
            return score / 4
        return score
    else:
        return proof_score if well_formed_proof else format_score


def compute_score_subem(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0, proof_score=0.3):
    """The scoring function for substring exact match (EM).

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score when the answer is wrong and the proof is malformed
        score: the score for the correct answer
        proof_score: partial credit awarded when premise/conclusion tags are well-formed,
            even if the final answer is missing or incorrect
    """
    answer = extract_solution(solution_str=solution_str)
    well_formed_proof, premises, conclusions = check_proof_structure(solution_str)
    do_print = random.randint(1, 64) == 1

    if do_print:
        print("--------------------------------")
        print(f"Golden answers: {ground_truth['target']}")
        print(f"Extracted answer: {answer}")
        print(f"Proof well-formed: {well_formed_proof}")
        for i, premise in enumerate(premises, 1):
            print(f"  <premise {i}>: {premise}")
        for conclusion in conclusions:
            print(f"  <conclusion>: {conclusion}")
        print(f"Solution string: {solution_str}")

    if answer is None:
        return proof_score if well_formed_proof else 0

    if subem_check(answer, ground_truth["target"]):
        return score
    else:
        return proof_score if well_formed_proof else format_score
