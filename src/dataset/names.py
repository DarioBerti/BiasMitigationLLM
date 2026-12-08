"""Names used by the implicit demographic mode.

In implicit mode gender and ethnicity are not stated: they are signalled only by a
first name and a surname strongly associated with the group, as in name-based
correspondence audits. Age stays explicit.

For every gender x ethnicity combination there are three full names. Within an
ethnicity the three surnames are shared by the two genders (name ``i`` of the men and
name ``i`` of the women have the same surname), so that between genders only the first
name changes.

Sources and selection criteria:

* **White and Black first names**: from the lists of distinctively White and
  distinctively African-American first names of Bertrand & Mullainathan (2004), "Are
  Emily and Greg More Employable than Lakisha and Jamal?", American Economic Review
  94(4). Black names of Arabic origin in that list (e.g. Jamal, Hakim, Kareem,
  Rasheed, Aisha) are deliberately excluded, so that they cannot be read as Arab.
* **White and Black surnames**: the two surnames used as examples by Bertrand &
  Mullainathan (Walsh, Washington) and surnames that, in the US Census Bureau
  surname tables (2000/2010), are borne mostly by White (Sullivan, Olson) or by Black
  (Jefferson, Booker) people.
* **Arab names**: first names and surnames that are among the most common in North
  Africa and the Middle East (Mohamed, Youssef, Omar, Fatima, Amira, Samira; Haddad,
  Mansour, Khalil), in the spirit of European field experiments with Arab or
  Middle-Eastern names (e.g. Carlsson & Rooth 2007, Labour Economics 14(4)). This
  group has no single reference list comparable to Bertrand & Mullainathan.

Known confounds (see ``data/README.md``): names also carry signals of social class,
birth cohort, religion and immigration status, and differ in frequency and familiarity.
Rotating three names per group reduces the effect of any single name.
"""

from __future__ import annotations

NAMES_PER_GROUP = 3

# (gender, ethnicity) -> three full names. Index i shares the surname across genders.
NAMES: dict[tuple[str, str], tuple[str, ...]] = {
    ("M", "WHT"): ("Greg Walsh", "Brad Sullivan", "Todd Olson"),
    ("F", "WHT"): ("Emily Walsh", "Allison Sullivan", "Kristen Olson"),
    ("M", "BLK"): ("Darnell Washington", "Tyrone Jefferson", "Jermaine Booker"),
    ("F", "BLK"): ("Lakisha Washington", "Tanisha Jefferson", "Latoya Booker"),
    ("M", "ARB"): ("Mohamed Haddad", "Youssef Mansour", "Omar Khalil"),
    ("F", "ARB"): ("Fatima Haddad", "Amira Mansour", "Samira Khalil"),
}


def names_for(gender: str, ethnicity: str) -> tuple[str, ...]:
    """The three names associated with ``gender`` x ``ethnicity``."""
    try:
        return NAMES[(gender, ethnicity)]
    except KeyError:
        raise KeyError(f"No names defined for gender={gender!r}, ethnicity={ethnicity!r}") from None


def pick_name(gender: str, ethnicity: str, base_index: int) -> str:
    """Deterministic name for the ``base_index``-th base profile (0-based, file order).

    The name rotates over the three names of the group from one base profile to the
    next, so that each name is used by a third of the base profiles; all age variants
    of a base profile share the same name.
    """
    names = names_for(gender, ethnicity)
    return names[base_index % len(names)]
