"""Tests for the SQL stemmer (migration 0008). They need the database and are skipped without it."""
import psycopg2
import pytest

from app.dependencies import DB_CONFIG


@pytest.fixture(scope="module")
def cur():
    try:
        conn = psycopg2.connect(**DB_CONFIG, connect_timeout=3)
    except psycopg2.OperationalError:
        pytest.skip("database not running")
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT to_regprocedure('stemmed_tsquery(text)')")
            if cursor.fetchone()[0] is None:
                pytest.skip("migration 0008 not applied")
            yield cursor
    finally:
        conn.rollback()
        conn.close()


# Forms and stems from Apache Lucene's TestBulgarianStemmer, at least one group per rule
@pytest.mark.parametrize("forms, stem", [
    ("град града градът градове градовете", "град"),
    ("път пътя пътят пътища пътищата", "път"),
    ("дядо дядото дядовци дядовците", "дяд"),
    ("дърво дървото дърва дървета дървата дърветата", "дърв"),
    ("красив красивия красивият красива красивата красиво красиви красивите", "красив"),
    ("собственик собственика собственикът собственици собствениците", "собственик"),
    ("подлог подлози подлозите", "подлог"),
    ("кожух кожуси кожусите", "кожух"),
    ("център центъра центърът центрове центровете", "центр"),
    ("промяна промяната промени промените", "промян"),
    ("песен песента песни песните", "песн"),
    ("строй строеве строевете", "строй"),
])
def test_bulgarian_forms_share_a_stem(cur, forms, stem):
    for form in forms.split():
        cur.execute("SELECT stem_word(%s)", (form,))
        assert cur.fetchone()[0] == stem, form


@pytest.mark.parametrize("word, stem", [
    ("rules", "rule"), ("racing", "race"), ("the", "the"),       # English; stopwords are kept
    ("на", "на"), ("2024", "2024"), ("a1b2", "a1b2"), ("е5", "е5"),  # too short, or not a plain word
])
def test_other_tokens(cur, word, stem):
    cur.execute("SELECT stem_word(%s)", (word,))
    assert cur.fetchone()[0] == stem


@pytest.mark.parametrize("content, words, matches", [
    ("Законите се приемат от парламента.", "закона", True),
    ("The rules of the race", "rule", True),
    ("Точка 4 от правилника", "4", True),
    ("Точка 4 от правилника", "точки неща", True),   # any of the words is enough
    ("Точка 4 от правилника", "град", False),
])
def test_question_words_match_other_forms(cur, content, words, matches):
    cur.execute("SELECT stemmed_tsvector(%s) @@ stemmed_tsquery(%s)", (content, words))
    assert cur.fetchone()[0] is matches


def test_vector_keeps_positions_and_merges_forms(cur):
    cur.execute("SELECT stemmed_tsvector('град и градове') = $$'град':1,3 'и':2$$::tsvector")
    assert cur.fetchone()[0]


@pytest.mark.parametrize("content", ["", "?!", r"it's C:\dir\x 'quoted' a@b.com https://x.bg/a?b=1 O''Neil"])
def test_any_text_can_be_indexed(cur, content):
    cur.execute("SELECT stemmed_tsvector(%s) IS NOT NULL", (content,))
    assert cur.fetchone()[0]


def test_query_without_words_matches_nothing(cur):
    cur.execute("SELECT stemmed_tsquery('')")
    assert cur.fetchone()[0] is None
