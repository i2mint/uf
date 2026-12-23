"""What decorators say reaches the app, and values of registered types are converted."""

from datetime import date, datetime, time
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, Optional
from uuid import UUID

import pytest

from uf import (
    FunctionGroup,
    FunctionSpecStore,
    InputTransformRegistry,
    RjsfFieldConfig,
    field_config,
    get_field_config,
    group,
    hidden,
    mk_grouped_app,
    mk_rjsf_app,
    ui_config,
    get_example,
    with_example,
)
from uf.templates import generate_index_html

testclient = pytest.importorskip("fastapi.testclient")


def _client(funcs, **kwargs):
    app = mk_rjsf_app(funcs, **kwargs)
    return testclient.TestClient(app, raise_server_exceptions=False)


# ------------------------------------------------------------------------- Metadata


@ui_config(title="Sign up", description="Make an account", order=2)
@group("Users")
@field_config(email=get_field_config("email"), bio=RjsfFieldConfig(widget="textarea"))
@with_example("a@b.org", bio="Hi")
def register(email: str, bio: str = ""):
    """The docstring."""


@ui_config(group="Users", order=1)
def find(name: str):
    """Find a user."""


@hidden
def secret(x: int) -> int:
    return x


def plain(x: int):
    """Do it."""


def test_field_settings_and_examples_are_in_the_spec():
    spec = _client([register]).get("/api/functions/register/spec").json()
    email, bio = (spec["schema"]["properties"][name] for name in ("email", "bio"))
    assert (email["format"], email["examples"]) == ("email", ["a@b.org"])
    assert bio["examples"] == ["Hi"]
    assert spec["uiSchema"]["email"]["ui:widget"] == "email"
    assert spec["uiSchema"]["email"]["ui:autofocus"] is True  # what ju said is kept
    assert spec["uiSchema"]["bio"]["ui:widget"] == "textarea"
    assert spec["schema"]["title"] == "Sign up"
    assert spec["schema"]["description"] == spec["description"] == "Make an account"


def test_metadata_without_ju(monkeypatch):
    monkeypatch.setattr("uf.specs._import_func_to_form_spec", lambda: None)
    spec = FunctionSpecStore([register])["register"]
    assert spec["schema"]["properties"]["email"]["format"] == "email"
    assert (spec["title"], spec["group"]) == ("Sign up", "Users")


def test_metadata_is_seen_through_a_partial():
    spec = FunctionSpecStore([partial(register, bio="")])["register"]
    assert spec["title"] == "Sign up"
    assert spec["schema"]["properties"]["email"]["format"] == "email"


def test_a_ui_schema_factory_wins_over_decorators():
    factory = lambda func: {"bio": {"ui:widget": "text"}}
    spec = FunctionSpecStore([register], ui_schema_factory=factory)["register"]
    assert spec["uiSchema"]["bio"] == {"ui:widget": "text"}


def test_an_example_that_does_not_fit_is_left_out():
    odd = with_example(1, 2, 3)(plain)
    other = with_example(x={1})(plain)
    assert get_example(plain) is None  # (nothing is written on the function given)
    for func in (odd, other):
        spec = FunctionSpecStore([func])["plain"]
        assert "examples" not in spec["schema"]["properties"]["x"]


def test_examples_and_defaults_of_registered_types_are_written_as_json():
    noon = datetime(2024, 1, 2, 12)

    config = RjsfFieldConfig(default=noon, ui_options={"min": noon})

    @field_config(when=config)
    @with_example(when=noon, x=float("nan"))
    def func(when: datetime, x: float): ...

    answer = _client([func]).get("/api/functions/func/spec")
    when, x = answer.json()["schema"]["properties"].values()
    assert "2024-01-02T12:00:00" in str(answer.json()["uiSchema"]["when"])
    assert when["default"] == when["examples"][0] == "2024-01-02T12:00:00"
    assert "examples" not in x


def test_a_decorated_function_leaves_the_one_it_is_made_from_as_it_was():
    def job(x: int): ...

    grouped = ui_config(group="G")(job)
    titled = ui_config(title="B")(job)
    specs = FunctionSpecStore({"a": hidden(job), "b": titled, "c": grouped, "d": job})
    assert _sidebar(specs) == ["B", "d", "G", "c"]


def test_a_form_is_named_as_its_function_is_served():
    specs = FunctionSpecStore({"twice": lambda x: 2 * x, "sum": plain, "s": register})
    titles = [spec["schema"]["title"] for spec in specs.values()]
    assert titles == ["twice", "sum", "Sign up"]


def test_titles_and_groups_are_text():
    func = ui_config(title="<b>", group="<i>")(plain)
    html = generate_index_html(FunctionSpecStore([func, ui_config(group=3)(find)]))
    assert "<b>" not in html and "<i>" not in html and "&lt;b&gt;" in html


def _sidebar(app_or_specs):
    specs = getattr(app_or_specs, "function_specs", app_or_specs)
    html = generate_index_html(specs).split('<div id="main">')[0].split("<body>")[1]
    lines = [line.strip() for line in html.splitlines()]
    starts = ('<div class="function-name">', '<h3 class="function-group">')
    return [x[len(s) : x.index("</")] for x in lines for s in starts if x.startswith(s)]


def test_the_sidebar_shows_titles_and_groups_and_not_hidden_functions():
    client = _client([register, secret, find, plain])
    assert _sidebar(client.app) == ["plain", "Users", "find", "Sign up"]
    assert client.post("/secret", json={"x": 3}).json() == 3  # still served


def test_the_sidebar_shows_the_groups_of_a_grouped_app():
    groups = [
        FunctionGroup("Last", [plain], order=2),
        FunctionGroup("First", {"look": find, "add": register}, order=1),
    ]
    expected = ["First", "look", "Sign up", "Last", "plain"]
    assert _sidebar(mk_grouped_app(groups)) == expected


def test_stacked_decorators_add_up():
    from uf import get_ui_config

    @ui_config(title="Outer", fields={"a": RjsfFieldConfig(title="A")})
    @hidden
    @ui_config(title="Inner", icon="i", fields={"b": RjsfFieldConfig(title="B")})
    def func(a, b): ...

    config = get_ui_config(func)
    assert (config["title"], config["icon"], config["hidden"]) == ("Outer", "i", True)
    assert list(config["fields"]) == ["b", "a"]


# ---------------------------------------------------------------------- Conversions


def types_of(
    when: datetime,
    path: "Path" = Path("x"),
    price: Optional[Decimal] = None,
    text: str = "",
) -> list:
    return [type(x).__mro__[-2].__name__ for x in (when, path, price, text)]


def shift(day: date, by: Decimal = Decimal("0.1")):
    return {"day": day, "all": (by, [Path("a") / "b"])}


async def later(when: datetime) -> datetime:
    return when.replace(year=2000)


class Echo:
    def __call__(self, when: "datetime"):
        return type(when).__name__


def test_inputs_and_results_of_registered_types_are_converted():
    client = _client([types_of, shift, later, Echo()])
    when = "2024-01-02T03:04:05"
    args = {"when": when, "path": "a/b", "price": 1.1, "text": when}
    assert client.post("/types_of", json=args).json()[0] == "date"
    assert client.post("/types_of", json=args).json()[2:] == ["Decimal", "str"]
    assert client.post("/types_of", json={"when": when}).json()[2] == "NoneType"
    assert client.post("/shift", json={"day": "2024-01-02", "by": 0.1}).json() == {
        "day": "2024-01-02",
        "all": [0.1, [str(Path("a/b"))]],
    }
    assert client.post("/later", json={"when": when}).json() == "2000-01-02T03:04:05"
    assert client.post("/Echo", json={"when": when}).json() == "datetime"


def test_a_datetime_ending_with_z_is_read():
    json = {"when": "2024-01-02T03:04:05.000Z"}
    answer = _client([later]).post("/later", json=json).json()
    assert answer == "2000-01-02T03:04:05+00:00"


def test_decimals_are_read_as_they_are_written():
    double = lambda x: str(2 * x)
    double.__annotations__ = {"x": Decimal}
    assert _client({"double": double}).post("/double", json={"x": 1.1}).json() == "2.2"


def test_a_value_that_does_not_convert_is_the_callers_error():
    answer = _client([later]).post("/later", json={"when": "soon"})
    assert answer.status_code == 422
    assert answer.json()["detail"] == "Parameter 'when' is not a valid datetime"


@pytest.mark.parametrize("value", [5, True, [1], {"a": 1}])
@pytest.mark.parametrize("py_type", [datetime, date, time, UUID, Path])
def test_a_value_of_another_json_type_does_not_convert(py_type, value):
    def func(x): ...

    func.__annotations__ = {"x": py_type}
    assert _client([func]).post("/func", json={"x": value}).status_code == 422


@pytest.mark.parametrize(
    "py_type, default",
    [(datetime, "now"), (Decimal, "auto"), (UUID, ""), (Path, ""), (Path, False)],
)
def test_a_default_of_another_type_is_left_as_it_is(py_type, default):
    def func(x=default):
        return [type(x).__name__, x]

    func.__annotations__ = {"x": py_type}
    client = _client([func])
    for json in ({}, {"x": default}):
        assert client.post("/func", json=json).json() == [
            type(default).__name__,
            default,
        ]


def test_an_annotation_that_cannot_be_hashed_is_passed_by():
    def func(x: Annotated[int, ["positive"]], y: Literal["a"] = "a"):
        return [x, y]

    assert _client([func]).post("/func", json={"x": 1}).json() == [1, "a"]


def test_string_annotations_of_a_class_are_read():
    class Event:
        def __init__(self, when: "datetime"):
            self.kind = type(when).__name__

    json = {"when": "2024-01-02T03:04:05"}
    assert _client([Event]).post("/Event", json=json).json() == {"kind": "datetime"}


@pytest.mark.parametrize(
    "number, expected",
    [
        ("1.5", 1.5),
        ("2", 2),
        ("12345678901234567890", 12345678901234567890),
        ("NaN", "NaN"),
    ],
)
def test_decimals_are_answered_as_numbers(number, expected):
    func = {"f": lambda: {"x": Decimal(number)}}
    assert _client(func).post("/f", json={}).json() == {"x": expected}


def test_a_conversion_registered_with_qh_is_left_to_qh():
    from qh.types import _global_registry, register_type

    class Price(Decimal): ...

    register_type(Price, to_json=lambda x: f"{x} EUR", from_json=Price)
    try:
        answer = _client({"f": lambda: Price("1.10")}).post("/f", json={}).json()
    finally:
        _global_registry.unregister(Price)
    assert answer == "1.10 EUR"


def test_a_conversion_registered_with_uf_wins_over_the_one_qh_comes_with(monkeypatch):
    np = pytest.importorskip("numpy")
    from uf import trans

    registry = trans.get_global_registry()
    handlers = {
        np.ndarray: {"to_json": lambda a: list(a.shape)},
        **registry._type_handlers,
    }
    monkeypatch.setattr(registry, "_type_handlers", handlers)
    client = _client({"f": lambda: np.zeros((2, 3))})
    assert client.post("/f", json={}).json() == [2, 3]


def test_the_conversion_of_the_nearest_type_is_used(monkeypatch):
    from qh.types import register_type
    from uf import trans

    class Base: ...

    class Sub(Base): ...

    registry = trans.get_global_registry()
    handlers = {Base: {"to_json": lambda x: "base"}, **registry._type_handlers}
    monkeypatch.setattr(registry, "_type_handlers", handlers)
    register_type(Sub, to_json=lambda x: "sub", from_json=Sub)
    client = _client({"base": lambda: Base(), "sub": lambda: Sub()})
    assert client.post("/base", json={}).json() == "base"
    assert client.post("/sub", json={}).json() == "sub"


@pytest.mark.parametrize("number", ["9" * 309 + ".5", "9" * 309, "-1E+400"])
def test_a_decimal_beyond_a_float_is_answered(number):
    def echo(x: Decimal):
        return x

    answer = _client([echo]).post("/echo", json={"x": number})
    assert answer.status_code == 200
    assert Decimal(str(answer.json())) == Decimal(number)


def test_only_the_annotation_that_cannot_be_read_is_left_out():
    def f(n: "int", when: "date", other: "OnlyForTypeCheckers" = None):  # noqa: F821
        return [type(n).__name__, type(when).__name__]

    client = _client([f])
    json = {"n": 1, "when": "2024-01-02"}
    assert client.post("/f", json=json).json() == ["int", "date"]
    assert client.post("/f", json={"n": 1, "when": "no"}).status_code == 422


@pytest.mark.parametrize("value", [{(0, 1): 2}, {date(2024, 1, 2): 1}])
def test_a_value_with_keys_json_cannot_hold_leaves_the_form(value):
    def f(x: dict):
        return x

    config = RjsfFieldConfig(default=value, ui_options={"o": value})
    for func in (with_example(x=value)(f), field_config(x=config)(f)):
        answer = _client([func]).get("/api/functions/f/spec")
        assert answer.status_code == 200
        assert "properties" in answer.json()["schema"]


def test_a_huge_decimal_is_answered_as_text():
    def echo(x: Decimal):
        return x

    answer = _client([echo]).post("/echo", json={"x": "1E+1000000"})
    assert answer.json() == "1E+1000000"


def test_classes_and_functions_with_annotations_that_cannot_be_read_are_served():
    class Fields(NamedTuple):
        when: "datetime"

    class New:
        def __new__(cls, when: "datetime"):
            return [type(when).__name__]

    class Partly:
        def __init__(self, x: "OnlyForTypeCheckers" = 1, *, y: int = 2):  # noqa: F821
            self.sum = x + y

    def func(x: "OnlyForTypeCheckers") -> "OnlyForTypeCheckers":  # noqa: F821
        return x

    client = _client([Fields, New, Partly, func])
    json = {"when": "2024-01-02T03:04:05"}
    assert client.post("/New", json=json).json() == ["datetime"]
    assert client.post("/Fields", json=json).json() == [json["when"]]
    assert client.post("/Partly", json={"x": 2}).json() == {"sum": 4}
    assert client.post("/func", json={"x": 3}).json() == 3


def test_a_conversion_of_a_json_type_does_not_change_the_forms(monkeypatch):
    from uf import trans

    registry = trans.get_global_registry()
    handlers = {str: {"to_json": str.upper}, **registry._type_handlers}
    monkeypatch.setattr(registry, "_type_handlers", handlers)
    schema = FunctionSpecStore([plain])["plain"]["schema"]
    assert schema["properties"]["x"]["type"] == "integer"


def test_a_registered_type_that_is_a_kind_of_text():
    class Code(str): ...

    registry = InputTransformRegistry()
    registry.register_type(Code, to_json=lambda c: {"code": c}, from_json=Code)
    registry.register_type(str, from_json=str.strip)
    trans = registry.mk_input_trans_for_funcs({"f": lambda x: x})
    assert trans("f", {"x": " a "}) == {"x": " a "}  # no annotation

    def f(x: str, y: Code): ...

    args = registry.mk_input_trans_for_funcs([f])("f", {"x": " a ", "y": "b"})
    assert args == {"x": "a", "y": "b"} and type(args["y"]) is Code
    assert registry.mk_output_trans()([Code("b"), "a"]) == [{"code": "b"}, "a"]


def test_own_conversions_replace_the_default_ones():
    class Point:
        def __init__(self, x):
            self.x = x

    def move(p: Point, when: datetime) -> Point:
        assert isinstance(when, str)
        return Point(p.x + 1)

    registry = InputTransformRegistry()
    registry.register_type(Point, to_json=lambda p: {"at": p.x}, from_json=Point)
    client = _client(
        [move],
        input_trans=registry.mk_input_trans_for_funcs([move]),
        output_trans=registry.mk_output_trans(),
    )
    assert client.post("/move", json={"p": 1, "when": "now"}).json() == {"at": 2}
