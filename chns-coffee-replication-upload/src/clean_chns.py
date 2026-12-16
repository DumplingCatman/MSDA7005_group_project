#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MSDA / 计算社会学：CHNS 咖啡消费社会分层分析——数据清洗脚本

用途
----
把桌面 7005 文件夹里已解压的 CHNS 表，合并成一份「个体嵌套于社区」的
宽表，供后续两层随机截距 Logistic 回归使用。

运行（在 VS Code 中直接运行本文件即可）
------------------------------------
依赖：pandas、pyarrow、pyreadstat

    pip install pandas pyarrow pyreadstat
    python clean_chns.py

也可使用本机已创建的虚拟环境：

    /Users/andyzeng/.cache/7005-chns-venv/bin/python clean_chns.py

重要说明
--------
1. CHNS 是追踪调查，正确的合并键是 IDind + WAVE，而不是只用 IDind。
   只用个人码会把不同年份的记录错误叠在一起。
2. 因变量 coffee_use 来自个人体检/生活方式表 pexam_00 中的问卷题 U37
   （DRINKS COFFEE?，成人问卷第十四节「水、茶与咖啡」）：
     1 = 喝咖啡，0 = 不喝；8、9、「不知道」与未回答记为缺失。
   该题从 1993 问到 2011 年；1989、1991 年公开表中 U37 全部缺失，
   2015 年个人问卷已取消喝咖啡题（U37 被改作其他题目），这三波
   会在 listwise 时被删掉。题目所在问卷章节因年份而异：2000 年约在
   体检/健康问卷第 45–47 题，2006 年是「喝咖啡史」一节，2011 年大致
   是第十四节「水、茶与咖啡」。公开表已把 2006/2011 问卷中的 U38a
   整理为 U38，脚本读 U38 即可。
   同时保留 U38（过去 30 天频率）和 U39（喝的当天平均杯数，约 240 ml）
   作补充；频率和杯数只在 coffee_use=1 时保留，以免跳答残留。
3. 官方 Diet Data 里的 c12diet 只有三大营养素均值，没有 FOODCODE，
   不能用来判断喝没喝咖啡。脚本仍会读取它，只作为「是否完成三日膳食」
   的标记，不作为因变量来源。若以后把 nutr3 放进 7005，脚本会额外
   生成 coffee_use_diet（WAVE>=2004，FOODCODE 167016 咖啡豆、
   167017 咖啡粉），但不覆盖问卷因变量。
4. 系统缺失码不会对所有变量一刀切地替换 9：
   例如职业 B4=9 是「普通士兵/警察」，教育 A12=9 才是「不知道」。
   只在代码簿标明 Unknown 的位置把 9 / 99 设为缺失。
5. 职业不再把农民和未工作者捆成「农林牧渔与无业」。在职者（B2=1）
   按 B4 分为白领管理、服务业、体力劳动者、农林牧渔、其他职业
   （B4=13 予以保留，不再删除）；未工作者（B2=0）按 B2A 分为退休、
   家务、未工作其他。官方 URBAN 不得用调查点类型 T2 代替。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

# ------------------------------------------------------------------------------
# 0. 路径与常量
# ------------------------------------------------------------------------------
# 默认读取桌面 7005；若脚本就放在该文件夹，也可改成 Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent.parent / "data"  # 清洗结果输出到 data/

# FCT 2002/2004：16-7-016 咖啡豆、16-7-017 咖啡粉（仅用于可选的膳食明细补充变量）
# 不纳入 16-7-018 咖啡伴侣（伴侣本身不是咖啡），也不纳入咖啡味冰激凌
COFFEE_FOODCODES = {167016, 167017}

# 系统缺失码：通用负值缺失；9 / 99 按变量单独处理
GENERIC_MISSING = {-9, -99, -999, -998}

# 建模关键字段（listwise deletion 用）
MODEL_VARS = ["coffee_use", "log_income", "edu", "occup", "urban", "age", "female"]

CANONICAL = {
    "idind": "IDind",
    "hhid": "hhid",
    "wave": "WAVE",
    "commid": "COMMID",
    "t1": "T1",
    "t2": "T2",
    "line": "line",
    "age": "age_survey",
    "urban": "urban",
    "gender": "GENDER",
    "west_dob_y": "WEST_DOB_Y",
    "moon_dob_y": "MOON_DOB_Y",
    "a11": "A11",
    "a12": "A12",
    "b2": "B2",
    "b2a": "B2A",
    "b4": "B4",
    "foodcode": "FOODCODE",
    "hhinc_pc": "hhinc_pc",
    "hhincimp": "HHINCimp",
    "hhincpc_cpi": "hhincpc_cpi",
    "diet": "diet",
    "stratum": "stratum",
    "u37": "U37",
    "u38": "U38",
    "u39": "U39",
}


# ------------------------------------------------------------------------------
# 1. 工具函数
# ------------------------------------------------------------------------------
def log(msg: str = "") -> None:
    """统一打印到终端，便于把运行日志复制进作业附录。"""
    print(msg, flush=True)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """把各表大小写不一的变量名统一成后续合并用的标准名。"""
    rename = {}
    for c in df.columns:
        key = c.lower()
        if key in CANONICAL:
            rename[c] = CANONICAL[key]
    return df.rename(columns=rename)


def to_int64(s: pd.Series) -> pd.Series:
    """ID 类变量在 SAS 里常是浮点，转成可空整数以免合并对不上。"""
    return pd.to_numeric(s, errors="coerce").round().astype("Int64")


def recode_generic_missing(s: pd.Series) -> pd.Series:
    """把 -9 / -99 / -999 / -998 这类系统缺失变成 NaN。"""
    s = pd.to_numeric(s, errors="coerce")
    return s.mask(s.isin(GENERIC_MISSING))


def read_sas(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    """读取 sas7bdat，统一编码与列名。"""
    df, _meta = pyreadstat.read_sas7bdat(str(path), encoding="latin1")
    df = normalize_columns(df)
    if usecols:
        keep = [c for c in usecols if c in df.columns]
        df = df[keep].copy()
    return df


def find_file(*needles: str) -> Path | None:
    """在 7005 下按文件名关键字查找第一份 sas7bdat（忽略 zip 内未解压文件）。"""
    hits = []
    for p in ROOT.rglob("*.sas7bdat"):
        name = p.name.lower()
        if all(n.lower() in name for n in needles):
            hits.append(p)
    if not hits:
        return None
    # 优先更短、更「正式」的文件名，避免误读 raw 备份
    hits.sort(key=lambda p: (len(p.name), str(p)))
    return hits[0]


def find_foodcode_file() -> Path | None:
    """搜索含 FOODCODE 的膳食明细表（官方个人三日膳食通常是 nutr3）。"""
    skip = {
        "c12diet.sas7bdat",
        "hhinc_10.sas7bdat",
        "indinc_10.sas7bdat",
        "urban_11.sas7bdat",
        "mast_pub_12.sas7bdat",
        "educ_12.sas7bdat",
        "jobs_12.sas7bdat",
        "surveys_pub_12.sas7bdat",
        "pexam_00.sas7bdat",
        "foods_12.sas7bdat",
    }
    for p in sorted(ROOT.rglob("*.sas7bdat"), key=lambda x: x.name.lower()):
        if p.name.lower() in skip:
            continue
        try:
            _df, meta = pyreadstat.read_sas7bdat(str(p), metadataonly=True)
        except Exception:
            continue
        cols = {c.lower() for c in meta.column_names}
        if "foodcode" in cols:
            return p
    return None


def normalize_foodcode(x) -> int | pd.NA:
    """把 FOODCODE 规范成 6 位整数。"""
    if pd.isna(x):
        return pd.NA
    s = "".join(ch for ch in str(x).strip() if ch.isdigit())
    if not s:
        return pd.NA
    s = s.zfill(6) if len(s) <= 6 else s
    try:
        return int(s)
    except ValueError:
        return pd.NA


# ------------------------------------------------------------------------------
# 2. 读取各表
# ------------------------------------------------------------------------------
def load_surveys() -> pd.DataFrame:
    path = find_file("surveys_pub_12")
    if path is None:
        raise FileNotFoundError("找不到 surveys_pub_12.sas7bdat（个人调查参与主表）")
    log(f"读取个人调查参与表：{path}")
    df = read_sas(
        path,
        usecols=["IDind", "hhid", "WAVE", "COMMID", "T1", "T2", "urban", "age_survey", "diet", "stratum", "line"],
    )
    df["IDind"] = to_int64(df["IDind"])
    df["hhid"] = to_int64(df["hhid"])
    df["WAVE"] = to_int64(df["WAVE"])
    df["COMMID"] = to_int64(df["COMMID"])
    df["T1"] = to_int64(df["T1"])
    df["T2"] = recode_generic_missing(df["T2"])
    df["urban"] = recode_generic_missing(df["urban"])
    df["age_survey"] = recode_generic_missing(df["age_survey"])
    # surveys 里 age=99 在代码簿中是真实高龄，不是缺失（最大到 101）
    return df.drop_duplicates(["IDind", "WAVE"], keep="first")


def load_master() -> pd.DataFrame:
    path = find_file("mast_pub_12")
    if path is None:
        raise FileNotFoundError("找不到 mast_pub_12.sas7bdat（个人主文件）")
    log(f"读取个人主文件：{path}")
    df = read_sas(path, usecols=["IDind", "GENDER", "WEST_DOB_Y", "MOON_DOB_Y"])
    df["IDind"] = to_int64(df["IDind"])
    df["GENDER"] = recode_generic_missing(df["GENDER"])
    df["WEST_DOB_Y"] = recode_generic_missing(df["WEST_DOB_Y"])
    if "MOON_DOB_Y" in df.columns:
        df["MOON_DOB_Y"] = recode_generic_missing(df["MOON_DOB_Y"])
    return df.drop_duplicates("IDind", keep="first")


def load_educ() -> pd.DataFrame:
    path = find_file("educ_12")
    if path is None:
        raise FileNotFoundError("找不到 educ_12.sas7bdat")
    log(f"读取教育表：{path}")
    df = read_sas(path, usecols=["IDind", "WAVE", "A11", "A12"])
    df["IDind"] = to_int64(df["IDind"])
    df["WAVE"] = to_int64(df["WAVE"])
    df["A11"] = recode_generic_missing(df["A11"])
    # A12=9 在代码簿中为 Unknown，需要剔除；0=未上过学是有效值
    df["A12"] = recode_generic_missing(df["A12"])
    df["A12"] = df["A12"].mask(df["A12"] == 9)
    return df.drop_duplicates(["IDind", "WAVE"], keep="first")


def load_jobs() -> pd.DataFrame:
    path = find_file("jobs_12")
    if path is None:
        raise FileNotFoundError("找不到 jobs_12.sas7bdat")
    log(f"读取职业表：{path}")
    df = read_sas(path, usecols=["IDind", "WAVE", "B2", "B2A", "B4"])
    df["IDind"] = to_int64(df["IDind"])
    df["WAVE"] = to_int64(df["WAVE"])
    df["B2"] = recode_generic_missing(df["B2"])
    # B2 应为 0/1；偶发 2 视为无效
    df["B2"] = df["B2"].where(df["B2"].isin([0, 1]))
    df["B2A"] = recode_generic_missing(df["B2A"])
    df["B2A"] = df["B2A"].mask(df["B2A"] == 9)  # 9=Unknown
    # B4=9 是普通士兵，不是缺失；只有 -9 是 Unknown
    df["B4"] = recode_generic_missing(df["B4"])
    return df.drop_duplicates(["IDind", "WAVE"], keep="first")


def load_hhinc() -> pd.DataFrame:
    path = find_file("hhinc_10")
    if path is None:
        raise FileNotFoundError("找不到 hhinc_10.sas7bdat（官方构造的家庭收入）")
    log(f"读取官方家庭收入构造表：{path}")
    df = read_sas(
        path,
        usecols=["hhid", "WAVE", "COMMID", "T1", "urban", "hhinc_pc", "hhincpc_cpi", "hhsize", "HHINCimp"],
    )
    df["hhid"] = to_int64(df["hhid"])
    df["WAVE"] = to_int64(df["WAVE"])
    df["COMMID"] = to_int64(df["COMMID"]) if "COMMID" in df.columns else pd.Series(pd.NA, index=df.index, dtype="Int64")
    if "T1" in df.columns:
        df["T1"] = to_int64(df["T1"])
    if "urban" in df.columns:
        df["urban"] = recode_generic_missing(df["urban"])
    # 收入本身可以为 0 或负（净收入），这里先保留，后面再对对数做处理
    for c in ["hhinc_pc", "hhincpc_cpi"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # HHINCimp：官方标记，1=家庭净收入中有元素经过插补；0 是有效值，不能当缺失
    if "HHINCimp" in df.columns:
        df["HHINCimp"] = to_int64(df["HHINCimp"])
    return df.drop_duplicates(["hhid", "WAVE"], keep="first")


def load_c12diet() -> pd.DataFrame:
    path = find_file("c12diet")
    if path is None:
        log("未找到 c12diet.sas7bdat（构造膳食均值），将仅用 surveys 的 diet 标记识别膳食样本。")
        return pd.DataFrame(columns=["IDind", "WAVE"])
    log(f"读取构造膳食表（用于标记 1991-2011 年是否完成三日膳食）：{path}")
    df = read_sas(path, usecols=["IDind", "WAVE", "COMMID", "T1", "T2"])
    df["IDind"] = to_int64(df["IDind"])
    df["WAVE"] = to_int64(df["WAVE"])
    df["COMMID"] = to_int64(df["COMMID"])
    df["T1"] = to_int64(df["T1"])
    df["diet_c12"] = 1
    return df.drop_duplicates(["IDind", "WAVE"], keep="first")


def load_pexam_coffee() -> tuple[pd.DataFrame | None, dict]:
    """
    从个人体检/生活方式表读取问卷咖啡题，生成每人每年的 coffee_use。
    U37：0=不喝，1=喝；8、9 视为不知道/无效。
    """
    audit = {"path": None, "n_rows": 0, "n_yes": 0, "n_no": 0, "n_defined": 0, "by_wave": {}}
    path = find_file("pexam_00")
    if path is None:
        return None, audit

    log(f"读取个人体检/生活方式表（问卷咖啡题 U37/U38/U39）：{path}")
    audit["path"] = str(path)
    df = read_sas(path, usecols=["IDind", "WAVE", "U37", "U38", "U39"])
    if "IDind" not in df.columns or "WAVE" not in df.columns or "U37" not in df.columns:
        raise ValueError(f"{path.name} 缺少 IDind / WAVE / U37，实际列为：{list(df.columns)}")

    df["IDind"] = to_int64(df["IDind"])
    df["WAVE"] = to_int64(df["WAVE"])
    u37 = recode_generic_missing(df["U37"])
    # 8、9 不是有效的是否回答
    u37 = u37.where(u37.isin([0, 1]))

    df["coffee_use"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[u37 == 1, "coffee_use"] = 1
    df.loc[u37 == 0, "coffee_use"] = 0
    df["U37"] = recode_generic_missing(df["U37"]).astype("Int64")

    if "U38" in df.columns:
        freq = recode_generic_missing(df["U38"])
        freq = freq.mask(freq == 9)  # 9=不知道
        df["coffee_freq"] = freq.astype("Int64")
    else:
        df["coffee_freq"] = pd.Series(pd.NA, index=df.index, dtype="Int64")

    if "U39" in df.columns:
        cups = recode_generic_missing(df["U39"])
        # 99 是代码簿式缺失；超过 20 杯视为录入错误
        cups = cups.mask((cups == 99) | (cups > 20))
        df["coffee_cups"] = cups
    else:
        df["coffee_cups"] = np.nan

    df = df.drop_duplicates(["IDind", "WAVE"], keep="first")
    df["in_pexam"] = 1
    audit["n_rows"] = int(len(df))
    audit["n_yes"] = int((df["coffee_use"] == 1).sum())
    audit["n_no"] = int((df["coffee_use"] == 0).sum())
    audit["n_defined"] = int(df["coffee_use"].notna().sum())
    by = (
        df.dropna(subset=["coffee_use"])
        .groupby("WAVE")["coffee_use"]
        .agg(n="size", drinkers="sum")
        .astype(int)
    )
    audit["by_wave"] = {int(w): {"n": int(r.n), "drinkers": int(r.drinkers)} for w, r in by.iterrows()}
    return df[["IDind", "WAVE", "coffee_use", "U37", "coffee_freq", "coffee_cups", "in_pexam"]], audit


def load_coffee_diet(food_path: Path | None) -> tuple[pd.DataFrame | None, dict]:
    """可选：若以后有 nutr3，生成 coffee_use_diet，不覆盖问卷因变量。"""
    audit = {"food_path": None, "n_rows": 0, "n_coffee_rows": 0, "codes_found": {}, "n_person_waves": 0}
    if food_path is None:
        return None, audit

    log(f"读取膳食明细（含 FOODCODE，仅作补充变量 coffee_use_diet）：{food_path}")
    audit["food_path"] = str(food_path)
    df = read_sas(food_path)
    if "IDind" not in df.columns or "WAVE" not in df.columns or "FOODCODE" not in df.columns:
        raise ValueError(
            f"{food_path.name} 缺少 IDind / WAVE / FOODCODE 中的列，实际列为：{list(df.columns)}"
        )
    df["IDind"] = to_int64(df["IDind"])
    df["WAVE"] = to_int64(df["WAVE"])
    df["FOODCODE_N"] = df["FOODCODE"].map(normalize_foodcode)
    audit["n_rows"] = int(len(df))

    coffee_rows = df[df["FOODCODE_N"].isin(COFFEE_FOODCODES)]
    audit["n_coffee_rows"] = int(len(coffee_rows))
    audit["codes_found"] = {
        int(k): int(v) for k, v in coffee_rows["FOODCODE_N"].value_counts().sort_index().items()
    }

    person = (
        df.loc[df["WAVE"] >= 2004, ["IDind", "WAVE"]]
        .dropna()
        .drop_duplicates()
        .assign(coffee_use_diet=0)
    )
    drinkers = (
        coffee_rows.loc[coffee_rows["WAVE"] >= 2004, ["IDind", "WAVE"]]
        .dropna()
        .drop_duplicates()
        .assign(coffee_use_diet=1)
    )
    person = person.merge(drinkers, on=["IDind", "WAVE"], how="left", suffixes=("", "_y"))
    person["coffee_use_diet"] = person["coffee_use_diet_y"].fillna(person["coffee_use_diet"]).astype("Int64")
    person = person.drop(columns=["coffee_use_diet_y"], errors="ignore")
    audit["n_person_waves"] = int(len(person))
    audit["n_drinkers"] = int((person["coffee_use_diet"] == 1).sum())
    return person[["IDind", "WAVE", "coffee_use_diet"]], audit


# ------------------------------------------------------------------------------
# 3. 变量构造
# ------------------------------------------------------------------------------
def recode_edu(a12: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    教育重编码为 4 分类（剔除「不知道」A12=9，已在读取时处理）：
      1 小学及以下（0 未上学 / 1 小学）
      2 初中（2）
      3 高中中专（3 高中 / 4 中专或技校）
      4 大专及以上（5 大学或大专 / 6 硕士及以上）
    说明：任务书写的是「4 分类」并列举了「初中及以下 / 高中中专 / 大专及以上」。
    这里把「初中及以下」拆成小学及以下与初中，形成标准四分类，便于分层比较。
    """
    mapping = {
        0: 1,
        1: 1,
        2: 2,
        3: 3,
        4: 3,
        5: 4,
        6: 4,
    }
    labels = {1: "小学及以下", 2: "初中", 3: "高中中专", 4: "大专及以上"}
    edu = a12.map(mapping).astype("Int64")
    edu_label = edu.map(labels)
    return edu, edu_label


OCCUP_LABELS = {
    1: "白领管理",
    2: "服务业",
    3: "体力劳动者",
    4: "农林牧渔",
    5: "其他职业",
    6: "退休",
    7: "家务",
    8: "未工作其他",
}

B2A_LABELS = {
    1: "求职",
    2: "家务",
    3: "残疾",
    4: "学生",
    5: "退休",
    6: "未到就业年龄",
    7: "其他",
}


def recode_occup(b4: pd.Series, b2: pd.Series, b2a: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    职业/劳动状态重编码：在职按 B4，未工作按 B2A，不把农民和未工作者捆在一类。

    在职（B2=1）：
      1 白领管理：高级/初级专业技术人员、管理者、办事人员、军官警官、文体专业人员
      2 服务业：服务人员、1991 年「小家庭经营」
      3 体力劳动者：技术工人、非技术工人、普通士兵、司机
      4 农林牧渔：农民/渔民/猎人（B4=5）
      5 其他职业：B4=13，予以保留，不再因无法归入前四类而删除
    当前未工作（B2=0）：
      6 退休（B2A=5）
      7 家务（B2A=2）
      8 未工作其他：求职、残疾、学生、未到就业年龄、其他，以及原因缺失
    B4=15/16（家庭主妇/学生，仅 1989）若出现在未工作样本中，按 B2A 归类；
    若在职却是这两码，记为缺失。B4=9 是普通士兵，归入体力劳动者。
    """
    white = {1, 2, 3, 4, 8, 12}
    service = {11, 14}
    manual = {6, 7, 9, 10}

    occup = pd.Series(pd.NA, index=b4.index, dtype="Int64")
    working = b2 == 1
    not_working = b2 == 0

    occup = occup.mask(working & b4.isin(white), 1)
    occup = occup.mask(working & b4.isin(service), 2)
    occup = occup.mask(working & b4.isin(manual), 3)
    occup = occup.mask(working & (b4 == 5), 4)
    occup = occup.mask(working & (b4 == 13), 5)

    occup = occup.mask(not_working & (b2a == 5), 6)
    occup = occup.mask(not_working & (b2a == 2), 7)
    # 求职(1)、残疾(3)、学生(4)、未到就业年龄(6)、其他(7)，以及原因缺失
    other_nonwork = not_working & occup.isna()
    occup = occup.mask(other_nonwork, 8)

    return occup.astype("Int64"), occup.map(OCCUP_LABELS)


def add_constructed_vars(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # 年龄：优先用 surveys 官方计算年龄；没有再用「调查年 - 公历出生年」
    age = pd.to_numeric(out.get("age_survey"), errors="coerce").astype("float64")
    if "WEST_DOB_Y" in out.columns:
        fallback = (
            pd.to_numeric(out["WAVE"], errors="coerce")
            - pd.to_numeric(out["WEST_DOB_Y"], errors="coerce")
        ).astype("float64")
        age = age.fillna(fallback)
    out["age"] = age
    # 剔除 18 岁以下；异常高龄（>120）视为缺失
    out.loc[(out["age"] < 18) | (out["age"] > 120), "age"] = np.nan

    out["age_group"] = pd.cut(
        out["age"],
        bins=[17, 34, 54, 200],
        labels=["18-34", "35-54", "55+"],
        right=True,
    ).astype("string")

    # 性别：1=男，2=女
    gender = recode_generic_missing(out["GENDER"]) if "GENDER" in out.columns else pd.Series(np.nan, index=out.index)
    out["female"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[gender == 2, "female"] = 1
    out.loc[gender == 1, "female"] = 0

    # 城乡：只用官方 URBAN（0=郊区或乡村，1=城市/镇/县城）。
    # 不要用 T2 回填：T2 是调查点类型（1=城市点，2=农村点），与官方 URBAN
    # 不是同一概念（城市点里的郊区村应为 0，农村点里的县城/镇应为 1）。
    urban = recode_generic_missing(out["urban"]) if "urban" in out.columns else pd.Series(np.nan, index=out.index)
    out["urban"] = urban.astype("Int64")

    # 教育、职业
    out["edu"], out["edu_label"] = recode_edu(out["A12"]) if "A12" in out.columns else (pd.NA, pd.NA)
    b4 = out["B4"] if "B4" in out.columns else pd.Series(pd.NA, index=out.index, dtype="Int64")
    b2 = out["B2"] if "B2" in out.columns else pd.Series(pd.NA, index=out.index, dtype="Int64")
    b2a = out["B2A"] if "B2A" in out.columns else pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["occup"], out["occup_label"] = recode_occup(b4, b2, b2a)
    out["working"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[b2 == 1, "working"] = 1
    out.loc[b2 == 0, "working"] = 0
    out["b2a_label"] = b2a.map(B2A_LABELS)

    # 频率和杯数只在「喝咖啡」时保留，避免 U37=0 的跳答残留
    if "coffee_use" in out.columns:
        if "coffee_freq" in out.columns:
            out.loc[out["coffee_use"] != 1, "coffee_freq"] = pd.NA
        if "coffee_cups" in out.columns:
            out.loc[out["coffee_use"] != 1, "coffee_cups"] = np.nan

    if "in_pexam" in out.columns:
        out["in_pexam"] = out["in_pexam"].fillna(0).astype("Int64")
    else:
        out["in_pexam"] = pd.Series(0, index=out.index, dtype="Int64")

    # 收入：使用官方构造的「家庭人均净收入」（2015 年不变价），便于跨年比较
    # 名义人均净收入 hhinc_pc 一并保留。非正收入无法取对数，记为缺失。
    inc = pd.to_numeric(out.get("hhincpc_cpi"), errors="coerce").astype("float64")
    out["income_le0"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[inc.notna(), "income_le0"] = (inc <= 0).astype("Int64")
    # 只对正收入取对数，避免 log(0) / 负数警告
    out["log_income"] = np.log(inc.where(inc > 0))

    # 四分位数先按「成年且对数收入非缺失」切一版，listwise 之后会在最终样本上重切
    adult_valid = out["age"].notna() & out["log_income"].notna()
    out["income_q"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    if adult_valid.sum() >= 4:
        q = pd.qcut(out.loc[adult_valid, "log_income"], 4, labels=[1, 2, 3, 4], duplicates="drop")
        out.loc[adult_valid, "income_q"] = pd.to_numeric(q, errors="coerce").astype("Int64")
    for k in range(1, 5):
        out[f"income_q{k}"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
        out.loc[out["income_q"].notna(), f"income_q{k}"] = (out["income_q"] == k).astype("Int64")

    return out


def refresh_income_quartiles(df: pd.DataFrame) -> pd.DataFrame:
    """在最终分析样本上重切收入四分位，保证四组在建模样本里大致等分。"""
    out = df.copy()
    valid = out["log_income"].notna()
    out["income_q"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    if valid.sum() >= 4:
        q = pd.qcut(out.loc[valid, "log_income"], 4, labels=[1, 2, 3, 4], duplicates="drop")
        out.loc[valid, "income_q"] = pd.to_numeric(q, errors="coerce").astype("Int64")
    for k in range(1, 5):
        out[f"income_q{k}"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
        out.loc[out["income_q"].notna(), f"income_q{k}"] = (out["income_q"] == k).astype("Int64")
    return out


# ------------------------------------------------------------------------------
# 4. 合并、过滤、导出
# ------------------------------------------------------------------------------
def build_base(surveys: pd.DataFrame, c12diet: pd.DataFrame) -> pd.DataFrame:
    """
    分析基盘 = 所有调查人年（问卷因变量不要求完成三日膳食）。
    仍左连 c12diet，生成 diet_completer 标记，便于敏感性分析。
    """
    s = surveys.copy()
    if len(c12diet):
        s = s.merge(
            c12diet[["IDind", "WAVE"]].assign(_in_c12=1),
            on=["IDind", "WAVE"],
            how="left",
        )
    else:
        s["_in_c12"] = pd.NA
    s["diet_completer"] = (
        (s["_in_c12"] == 1) | ((s["WAVE"] == 2015) & (s.get("diet") == 1))
    ).astype("Int64")
    s = s.drop(columns=["_in_c12"], errors="ignore")
    log(f"调查人年基盘：{len(s)}，"
        f"其中完成三日膳食：{int(s['diet_completer'].fillna(0).sum())}，"
        f"波次={sorted(s['WAVE'].dropna().unique().tolist())}")
    return s


def listwise_and_report(df: pd.DataFrame, has_coffee: bool) -> pd.DataFrame:
    """第三步：对关键模型字段做无缺失过滤，并打印分组缺失报告。"""
    vars_used = [v for v in MODEL_VARS if v in df.columns]
    if not has_coffee:
        vars_used = [v for v in vars_used if v != "coffee_use"]
        log()
        log("【注意】当前无法构造 coffee_use，listwise 只针对分层自变量与控制变量。")
        log("        请确认 7005 中有 pexam_00.sas7bdat（含 U37）。")

    # 先限制在已有年龄（即已剔除 <18 与年龄缺失）的样本上报告
    work = df[df["age"].notna()].copy()
    log()
    log("=" * 72)
    log("缺失值与 listwise 删除报告（18 岁及以上）")
    log("=" * 72)
    log(f"过滤前成人样本 N = {len(work)}")
    log("因变量来源：pexam_00 问卷题 U37（是否喝咖啡），不是三日膳食明细。")

    log()
    log("各关键字段缺失人数（过滤前）：")
    for v in (["coffee_use"] if has_coffee else []) + ["log_income", "edu", "occup", "urban", "age", "female"]:
        if v not in work.columns:
            log(f"  {v:12s}  列不存在")
            continue
        n_miss = int(work[v].isna().sum())
        pct = 100 * n_miss / len(work) if len(work) else 0
        log(f"  {v:12s}  缺失 {n_miss:6d}  ({pct:5.1f}%)")

    if has_coffee and "coffee_use" in work.columns:
        log()
        log("按「不喝咖啡 vs 喝咖啡」分组的关键字段缺失：")
        header = f"{'组别':<12}{'N':>8}" + "".join(f"{v:>14}" for v in ["log_income", "edu", "occup", "urban", "female"])
        log(header)
        for use, name in [(0, "不喝咖啡"), (1, "喝咖啡")]:
            sub = work[work["coffee_use"] == use]
            cells = [f"{name:<12}{len(sub):>8}"]
            for v in ["log_income", "edu", "occup", "urban", "female"]:
                n_miss = int(sub[v].isna().sum()) if v in sub.columns else 0
                cells.append(f"{n_miss:>14}")
            log("".join(cells))
        n_y_miss = int(work["coffee_use"].isna().sum())
        if n_y_miss:
            log()
            log(f"coffee_use 缺失共 {n_y_miss} 人年，按原因拆分：")
            waves_not_asked = {1989, 1991, 2015}
            not_asked = work["WAVE"].isin(waves_not_asked) & work["coffee_use"].isna()
            asked = ~work["WAVE"].isin(waves_not_asked)
            in_px = work["in_pexam"].fillna(0).eq(1) if "in_pexam" in work.columns else pd.Series(False, index=work.index)
            u37 = work["U37"] if "U37" in work.columns else pd.Series(pd.NA, index=work.index)
            n_not_asked = int(not_asked.sum())
            n_no_pexam = int((asked & work["coffee_use"].isna() & ~in_px).sum())
            n_u37_empty = int((asked & in_px & work["coffee_use"].isna() & u37.isna()).sum())
            n_u37_8 = int((asked & in_px & work["coffee_use"].isna() & (u37 == 8)).sum())
            n_u37_9 = int((asked & in_px & work["coffee_use"].isna() & (u37 == 9)).sum())
            log(f"  未调查年份（1989/1991/2015，其中 2015 年问卷已取消该题）：{n_not_asked}")
            log(f"  1993–2011 年未进入 pexam：{n_no_pexam}")
            log(f"  已进入 pexam 但 U37 为空：{n_u37_empty}")
            log(f"  U37=8（拒绝）：{n_u37_8}；U37=9（不知道）：{n_u37_9}")
            by_wave_miss = (
                work.loc[work["coffee_use"].isna()]
                .groupby("WAVE")
                .size()
            )
            log("  按年缺失：" + "，".join(f"{int(w)}={int(v)}" for w, v in by_wave_miss.items()))
            if n_no_pexam:
                no_px = work[asked & work["coffee_use"].isna() & ~in_px]
                px_by = no_px.groupby("WAVE").size()
                log("  其中未进入 pexam 按年：" + "，".join(f"{int(w)}={int(v)}" for w, v in px_by.items()))
                log("  （1993、尤其 2000 年模块未参加需单独说明，不宜笼统写成「未答」。）")

    # listwise 逐步删除，并单独说明非正收入
    log()
    log("listwise 逐步删除：")
    n_prev = len(work)
    log(f"  成人样本：{n_prev}")
    step_df = work
    for v in vars_used:
        if v not in step_df.columns:
            continue
        if v == "log_income":
            inc = pd.to_numeric(step_df.get("hhincpc_cpi"), errors="coerce")
            n_inc_miss = int(inc.isna().sum())
            n_inc_le0 = int((inc <= 0).sum())
            n_inc_lt0 = int((inc < 0).sum())
            n_inc_eq0 = int((inc == 0).sum())
            if "coffee_use" in step_df.columns:
                has_y = step_df["coffee_use"].notna()
                le0 = has_y & inc.le(0)
                pos = has_y & inc.gt(0)
                if le0.any() or pos.any():
                    le0_rate = float(step_df.loc[le0, "coffee_use"].mean()) if le0.any() else float("nan")
                    pos_rate = float(step_df.loc[pos, "coffee_use"].mean()) if pos.any() else float("nan")
                    log(f"  其中已回答 U37 的人年：收入缺失 {int((has_y & inc.isna()).sum())}，"
                        f"非正收入 {int(le0.sum())}（<0 的 {int((has_y & (inc < 0)).sum())}，"
                        f"=0 的 {int((has_y & (inc == 0)).sum())}）；"
                        f"非正收入饮用率 {100 * le0_rate:.2f}%，正收入饮用率 {100 * pos_rate:.2f}%")
            log(f"  本步收入字段：hhincpc_cpi 缺失 {n_inc_miss}，≤0 的 {n_inc_le0}（<0 的 {n_inc_lt0}，=0 的 {n_inc_eq0}）；"
                f"非正收入因无法取对数被删，主模型仍只用正收入的对数")
        before = len(step_df)
        step_df = step_df.dropna(subset=[v])
        log(f"  删 {v} 缺失：{before} → {len(step_df)}（删 {before - len(step_df)}）")

    keep = work.dropna(subset=vars_used).copy()
    keep = refresh_income_quartiles(keep)
    log()
    log(f"listwise 删除后最终有效样本量 N = {len(keep)}")
    if has_coffee and "coffee_use" in keep.columns and len(keep):
        n1 = int((keep["coffee_use"] == 1).sum())
        n0 = int((keep["coffee_use"] == 0).sum())
        log(f"  其中 喝咖啡 = {n1}，不喝咖啡 = {n0}，饮用率 = {n1 / len(keep):.4f}")
        log("  社区数 COMMID = "
            f"{keep['COMMID'].nunique()}，省份数 T1 = {keep['T1'].nunique()}，"
            f"波次 = {sorted(keep['WAVE'].dropna().unique().tolist())}")
        if "HHINCimp" in keep.columns:
            n_imp = int((keep["HHINCimp"] == 1).sum())
            log(f"  家庭收入含官方插补（HHINCimp=1）：{n_imp}/{len(keep)}（{100 * n_imp / len(keep):.1f}%）")
        log()
        log("各波次喝咖啡人数：")
        wave_tab = (
            keep.groupby("WAVE")
            .agg(n=("coffee_use", "size"), drinkers=("coffee_use", "sum"))
            .astype(int)
        )
        for w, r in wave_tab.iterrows():
            rate = r.drinkers / r.n if r.n else 0
            log(f"  {int(w)}  N={r.n:6d}  喝咖啡={r.drinkers:5d}  ({100 * rate:5.2f}%)")
        log()
        log("教育：" + "，".join(
            f"{k} {int(v)}" for k, v in keep["edu_label"].value_counts().items()
        ))
        occup_order = [OCCUP_LABELS[i] for i in range(1, 9) if i in set(keep["occup"].dropna())]
        occup_counts = keep["occup_label"].value_counts()
        log("职业：" + "，".join(
            f"{k} {int(occup_counts.get(k, 0))}" for k in occup_order
        ))
        # 职业各类构成与饮用率，便于检查农民/未工作是否已拆开
        log("职业构成与饮用率：")
        for code, lab in OCCUP_LABELS.items():
            sub = keep[keep["occup"] == code]
            if not len(sub):
                continue
            rate = 100 * float(sub["coffee_use"].mean())
            extra = ""
            if code == 4:
                extra = f"；其中 B4=5（农民/渔民/猎人）{int((sub['B4'] == 5).sum())}"
            elif code == 8 and "B2A" in sub.columns:
                b2a_tab = sub["B2A"].map(B2A_LABELS).fillna("原因缺失").value_counts()
                extra = "；B2A 分布：" + "，".join(f"{k} {int(v)}" for k, v in b2a_tab.items())
            elif code in {6, 7} and "B2A" in sub.columns:
                extra = f"；B2A 非对应码 {int((sub['B2A'] != (5 if code == 6 else 2)).sum())}"
            log(f"  {lab}  N={len(sub):6d}  饮用率={rate:5.2f}%{extra}")
        if "working" in keep.columns:
            n_w = int((keep["working"] == 1).sum())
            n_nw = int((keep["working"] == 0).sum())
            log(f"  在职 working=1：{n_w}；当前未工作 working=0：{n_nw}")
            log("  （若只要在职者的职业效应，可在建模样本中限制 working=1。）")
        log("城乡：" + "，".join(
            f"{'城市' if k == 1 else '农村'} {int(v)}" for k, v in keep["urban"].value_counts().sort_index().items()
        ))
        log("性别：" + "，".join(
            f"{'女' if k == 1 else '男'} {int(v)}" for k, v in keep["female"].value_counts().sort_index().items()
        ))
        log("年龄组：" + "，".join(
            f"{k} {int(v)}" for k, v in keep["age_group"].value_counts().items()
        ))
        # 杯数/频率补充说明
        if "coffee_cups" in keep.columns:
            drinkers = keep[keep["coffee_use"] == 1]
            n_freq_m = int(drinkers["coffee_freq"].isna().sum()) if "coffee_freq" in drinkers.columns else 0
            n_cups_m = int(drinkers["coffee_cups"].isna().sum())
            n_cups_hi = int((drinkers["coffee_cups"] >= 10).sum())
            log()
            log(f"喝咖啡者中：频率缺失 {n_freq_m}，杯数缺失 {n_cups_m}，"
                f"杯数≥10（对约 240 ml 的杯来说偏高，使用时建议视为可疑）{n_cups_hi}。")
            log("杯数和频率仅在 U37=1 时保留，不改变主因变量 coffee_use。")
    log("=" * 72)
    return keep


def export_tables(df: pd.DataFrame) -> None:
    """导出 parquet（pyarrow）与 csv 备份，并尽量保留分类属性。"""
    out = df.copy()

    # 把标签列做成 category，写入 parquet 时由 pyarrow 保留字典编码
    for c in ["edu_label", "occup_label", "age_group", "b2a_label"]:
        if c in out.columns:
            out[c] = out[c].astype("category")

    # 交付列顺序：主键与嵌套变量在前，再是因变量与分层变量
    preferred = [
        "IDind", "WAVE", "hhid", "COMMID", "T1", "T2",
        "coffee_use", "U37", "coffee_freq", "coffee_cups", "in_pexam",
        "log_income", "hhincpc_cpi", "hhinc_pc", "income_q",
        "income_q1", "income_q2", "income_q3", "income_q4",
        "HHINCimp", "income_le0",
        "edu", "edu_label", "A12",
        "occup", "occup_label", "working", "B4", "B2", "B2A", "b2a_label",
        "urban", "age", "age_group", "female", "GENDER",
        "diet_completer",
    ]
    cols = [c for c in preferred if c in out.columns] + [c for c in out.columns if c not in preferred]
    out = out[cols]

    pq = OUT_DIR / "chns_coffee_clean.parquet"
    csv = OUT_DIR / "chns_coffee_clean.csv"
    out.to_parquet(pq, engine="pyarrow", index=False)
    out.to_csv(csv, index=False, encoding="utf-8-sig")
    log()
    log(f"已导出：{pq}  （{pq.stat().st_size} 字节）")
    log(f"已导出：{csv}  （{csv.stat().st_size} 字节）")
    log(f"宽表维度：{out.shape[0]} 行 × {out.shape[1]} 列")
    log("列名：" + ", ".join(map(str, out.columns)))


def main() -> int:
    log("CHNS 咖啡消费社会分层：开始清洗")
    log(f"数据根目录：{ROOT}")
    if not ROOT.exists():
        log(f"找不到数据目录：{ROOT}")
        return 1

    surveys = load_surveys()
    master = load_master()
    educ = load_educ()
    jobs = load_jobs()
    hhinc = load_hhinc()
    c12diet = load_c12diet()

    coffee, audit = load_pexam_coffee()
    has_coffee = coffee is not None and audit["n_defined"] > 0
    if has_coffee:
        log(f"问卷咖啡题：pexam 人年 {audit['n_rows']}，已回答 U37：{audit['n_defined']} "
            f"（喝咖啡 {audit['n_yes']}，不喝 {audit['n_no']}）")
        for w, d in audit["by_wave"].items():
            rate = d["drinkers"] / d["n"] if d["n"] else 0
            log(f"  {w}  已回答={d['n']:6d}  喝咖啡={d['drinkers']:5d}  ({100 * rate:5.2f}%)")
    else:
        log()
        log("【未找到 pexam_00 中的 U37】无法构造问卷因变量 coffee_use。")

    food_path = find_foodcode_file()
    diet_y, diet_audit = load_coffee_diet(food_path)
    if diet_y is not None:
        log(f"补充膳食明细：行数 {diet_audit['n_rows']}，咖啡食物记录 {diet_audit['n_coffee_rows']} 条 "
            f"{diet_audit['codes_found']}；2004+ 喝咖啡人年 {diet_audit.get('n_drinkers')}")

    # 以全部调查人年为左表，按 IDind + WAVE 左连接
    base = build_base(surveys, c12diet)
    log("左连接主表（个人主文件）……")
    df = base.merge(master, on="IDind", how="left")
    log("左连接教育、职业（IDind + WAVE）……")
    df = df.merge(educ, on=["IDind", "WAVE"], how="left")
    df = df.merge(jobs, on=["IDind", "WAVE"], how="left")
    log("左连接家庭人均净收入（hhid + WAVE）……")
    # 收入表也可能带 COMMID / T1 / urban；冲突时保留左表（surveys）已有值
    inc = hhinc.copy()
    overlap = [c for c in ["COMMID", "T1", "urban"] if c in inc.columns and c in df.columns]
    inc = inc.drop(columns=overlap)
    df = df.merge(inc, on=["hhid", "WAVE"], how="left")

    if has_coffee:
        df = df.merge(coffee, on=["IDind", "WAVE"], how="left")
    else:
        df["coffee_use"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
        df["in_pexam"] = pd.Series(0, index=df.index, dtype="Int64")

    if diet_y is not None:
        df = df.merge(diet_y, on=["IDind", "WAVE"], how="left")

    df = add_constructed_vars(df)
    clean = listwise_and_report(df, has_coffee=has_coffee)
    export_tables(clean)

    log()
    log("清洗完成。脚本位置：" + str(Path(__file__).resolve()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
