"""Input transformation integration for uf.

Provides a registry for custom type transformations that bridges between
RJSF form data and qh's input transformation system.
"""

import functools
import inspect
import re
import sys
import types
import typing
from typing import Callable, Iterable, Optional, Any, Type, Union
from collections.abc import Mapping
from uf.rjsf_config import RjsfFieldConfig
from uf.specs import name_funcs


class _InputConversionError(ValueError):
    """An input doesn't have the form its parameter's type is read from."""


# What JSON itself gives: a value of these types may still have to be converted
_JSON_TYPES = (str, int, float, bool, list, dict)


def _is_converted(value: Any, py_type: Any) -> bool:
    """Whether ``value`` is an object of ``py_type`` already (e.g. a default)."""
    return (
        isinstance(py_type, type)
        and isinstance(value, py_type)
        and not isinstance(value, _JSON_TYPES)
    )


def _type_to_read(annotation: Any) -> Any:
    """The type to read a parameter's value as: ``X`` for ``Optional[X]``.

    >>> _type_to_read(Optional[int]), _type_to_read(int)
    (<class 'int'>, <class 'int'>)
    """
    if typing.get_origin(annotation) in (Union, getattr(types, "UnionType", Union)):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _type_hints(obj) -> dict:
    """The annotations of ``obj``, without those whose text can't be read."""
    try:
        return typing.get_type_hints(obj)
    except Exception:  # a name that isn't defined, or anything the text raises
        pass
    hints = {}
    for owner in reversed(obj.__mro__) if inspect.isclass(obj) else [obj]:
        if inspect.isclass(owner):
            names = vars(sys.modules.get(owner.__module__, typing))
        else:
            names = getattr(inspect.unwrap(owner), "__globals__", {})
        for name, annotation in inspect.get_annotations(owner).items():
            alone = types.SimpleNamespace(__annotations__={name: annotation})
            try:
                hints.update(typing.get_type_hints(alone, names))
            except Exception:
                hints.pop(name, None)
    return hints


def _resolved_signature(func: Callable) -> inspect.Signature:
    """The signature of ``func``, string annotations replaced by what they name.

    An annotation whose text can't be read (it names something that is only imported for
    type checkers) is left out, as is what a class returns.
    """
    inner = func
    while isinstance(inner, functools.partial):
        inner = inner.func
    if inspect.isclass(inner):  # (the fields of a NamedTuple are those of the class)
        sources = (inner, type(inner).__call__, inner.__new__, inner.__init__)
    elif inspect.isroutine(inner):
        sources = (inner,)
    else:
        sources = (getattr(type(inner), "__call__", inner),)
    hints = {}
    for source in sources:
        hints.update(_type_hints(source))

    def resolved(name, annotation):
        if annotation is not inspect.Parameter.empty:
            annotation = hints.get(name, annotation)
        is_text = isinstance(annotation, (str, typing.ForwardRef))
        return inspect.Parameter.empty if is_text else annotation

    sig = inspect.signature(func)
    returned = "return", sig.return_annotation
    return sig.replace(
        parameters=[
            p.replace(annotation=resolved(p.name, p.annotation))
            for p in sig.parameters.values()
        ],
        return_annotation=(
            inspect.Signature.empty if inspect.isclass(inner) else resolved(*returned)
        ),
    )


def _annotated_params(func: Callable) -> dict[str, inspect.Parameter]:
    """The annotated parameters of ``func``, with the type to read each value as."""
    return {
        name: param.replace(annotation=_type_to_read(param.annotation))
        for name, param in _resolved_signature(func).parameters.items()
        if param.annotation is not inspect.Parameter.empty
    }


def _is_default(value: Any, param: inspect.Parameter) -> bool:
    """Whether ``value`` is the default of ``param`` (that need not be of its type)."""
    return type(value) is type(param.default) and value == param.default


class InputTransformRegistry:
    """Registry for custom type transformations.

    Integrates with qh's type registry and extends it for UI needs,
    allowing custom types to be properly handled in both the form
    interface and the HTTP service layer.

    Example:
        >>> from datetime import datetime
        >>> registry = InputTransformRegistry()
        >>>
        >>> # Register a custom type
        >>> registry.register_type(
        ...     datetime,
        ...     to_json=lambda dt: dt.isoformat(),
        ...     from_json=lambda s: datetime.fromisoformat(s),
        ...     ui_widget='datetime'
        ... )
    """

    def __init__(self):
        """Initialize the transformation registry."""
        self._type_handlers: dict[Type, dict] = {}

    def register_type(
        self,
        py_type: Type,
        *,
        to_json: Optional[Callable[[Any], Any]] = None,
        from_json: Optional[Callable[[Any], Any]] = None,
        ui_widget: Optional[str] = None,
        ui_config: Optional[RjsfFieldConfig] = None,
        json_schema_type: Optional[str] = None,
        json_schema_format: Optional[str] = None,
    ) -> None:
        """Register a type with both qh and UI configuration.

        Args:
            py_type: Python type to register
            to_json: Function to convert Python type to JSON-serializable
            from_json: Function to convert JSON to Python type
            ui_widget: RJSF widget to use for this type
            ui_config: Full RjsfFieldConfig for this type
            json_schema_type: JSON Schema type (e.g., 'string', 'number')
            json_schema_format: JSON Schema format (e.g., 'date-time', 'email')

        Example:
            >>> from pathlib import Path
            >>> registry = InputTransformRegistry()
            >>> registry.register_type(
            ...     Path,
            ...     to_json=str,
            ...     from_json=Path,
            ...     ui_widget='text',
            ...     json_schema_type='string'
            ... )
        """
        handler = {
            "to_json": to_json or (lambda x: x),
            "from_json": from_json or (lambda x: x),
        }

        # Build UI config
        if ui_config:
            handler["ui_config"] = ui_config
        else:
            # Build from individual params
            config = RjsfFieldConfig(widget=ui_widget)
            if json_schema_format:
                config.format = json_schema_format
            handler["ui_config"] = config

        if json_schema_type:
            handler["json_schema_type"] = json_schema_type
        if json_schema_format:
            handler["json_schema_format"] = json_schema_format

        self._type_handlers[py_type] = handler

    def get_handler(self, py_type: Type) -> Optional[dict]:
        """Get handler for a type.

        Args:
            py_type: Python type to look up

        Returns:
            Handler dict or None if not registered
        """
        return self._type_handlers.get(py_type)

    def _handler(self, py_type: Type) -> Optional[dict]:
        """The handler of a type, or of the first of its parents that has one."""
        handlers = map(self.get_handler, py_type.__mro__)
        return next((handler for handler in handlers if handler), None)

    def _reads(self, py_type: Any) -> bool:
        """Whether values can be read as ``py_type`` (not as one of its parents)."""
        try:
            return self.get_handler(py_type) is not None
        except TypeError:  # an annotation that can't be hashed
            return False

    def get_ui_config(self, py_type: Type) -> Optional[RjsfFieldConfig]:
        """Get UI configuration for a type.

        Args:
            py_type: Python type to look up

        Returns:
            RjsfFieldConfig or None if not registered
        """
        handler = self.get_handler(py_type)
        if handler:
            return handler.get("ui_config")
        return None

    def to_json(self, value: Any, py_type: Optional[Type] = None) -> Any:
        """Transform a Python value to JSON-serializable form.

        Args:
            value: Value to transform
            py_type: Optional type hint (uses type(value) if not provided)

        Returns:
            JSON-serializable value
        """
        if value is None:
            return None

        target_type = py_type or type(value)
        handler = self.get_handler(target_type)

        if handler and handler["to_json"]:
            return handler["to_json"](value)

        return value

    def from_json(self, value: Any, py_type: Type) -> Any:
        """Transform a JSON value to Python type.

        Args:
            value: JSON value to transform
            py_type: Target Python type

        Returns:
            Transformed value
        """
        if value is None:
            return None

        handler = self.get_handler(py_type)

        if handler and handler["from_json"]:
            return handler["from_json"](value)

        return value

    def mk_input_trans_for_funcs(
        self,
        funcs: Union[Iterable[Callable], Mapping],
    ) -> Callable:
        """Create the function that converts the inputs of ``funcs``, to give to
        ``mk_rjsf_app`` as ``input_trans``.

        Args:
            funcs: The functions, or a ``{name: function}`` mapping

        Returns:
            A function of the name of a function and its keyword arguments, returning
            these with the values of registered types converted. It raises
            ``_InputConversionError`` for a value that doesn't convert.

        Example:
            >>> from pathlib import Path
            >>> registry = InputTransformRegistry()
            >>> registry.register_type(Path, to_json=str, from_json=Path, json_schema_type='string')
            >>> def my_func(path: Path):
            ...     return str(path)
            >>> input_trans = registry.mk_input_trans_for_funcs([my_func])
            >>> callable(input_trans)  # pass it as ``mk_rjsf_app([my_func], input_trans=...)``
            True
        """
        params_of = {
            name: _annotated_params(func) for name, func in name_funcs(funcs).items()
        }

        def input_trans(func_name: str, kwargs: dict) -> dict:
            """Transform input kwargs based on registered types."""
            params = params_of.get(func_name, {})

            def convert(param_name, value):
                param = params.get(param_name)
                if param is None or not self._reads(param.annotation):
                    return value
                py_type = param.annotation
                if _is_converted(value, py_type) or _is_default(value, param):
                    return value
                try:
                    return self.from_json(value, py_type)
                except Exception as e:
                    raise _InputConversionError(
                        f"Parameter {param_name!r} is not a valid "
                        f"{getattr(py_type, '__name__', py_type)}"
                    ) from e

            return {name: convert(name, value) for name, value in kwargs.items()}

        return input_trans

    def mk_output_trans(self) -> Callable:
        """Create the function that converts results, to give to ``mk_rjsf_app`` as
        ``output_trans``.

        Returns:
            A function of a result, returning it with the values of registered types
            converted, also those in lists, tuples and dicts

        Example:
            >>> from decimal import Decimal
            >>> registry = InputTransformRegistry()
            >>> registry.register_type(Decimal, to_json=str, from_json=Decimal)
            >>> def my_func(): return Decimal('1.50')
            >>> output_trans = registry.mk_output_trans()
            >>> output_trans(Decimal('1.50'))
            '1.50'
            >>> # pass it as ``mk_rjsf_app([my_func], output_trans=output_trans)``
        """

        return self._mk_output_trans()

    def _mk_output_trans(self, *, leave=lambda py_type, handler: False) -> Callable:
        """Like ``mk_output_trans``, leaving results for which ``leave(type, handler)``."""

        def output_trans(result: Any) -> Any:
            """Transform output to JSON-serializable form."""
            if result is None:
                return None

            # Try to transform using registered handlers (a path is of a type of its own)
            handler = self._handler(type(result))
            if leave(type(result), handler):
                return result

            if handler and handler["to_json"]:
                return handler["to_json"](result)

            # Handle common collection types
            if isinstance(result, list):
                return [output_trans(item) for item in result]
            elif isinstance(result, dict):
                return {k: output_trans(v) for k, v in result.items()}
            elif isinstance(result, tuple):
                return [output_trans(item) for item in result]

            return result

        return output_trans

    def get_all_registered_types(self) -> list[Type]:
        """Get list of all registered types.

        Returns:
            List of registered Python types
        """
        return list(self._type_handlers.keys())


# Global registry instance for convenience
_global_registry = InputTransformRegistry()


def register_type(*args, **kwargs):
    """Register a type in the global registry.

    This is a convenience function that uses the global registry.
    See InputTransformRegistry.register_type for full documentation.
    """
    return _global_registry.register_type(*args, **kwargs)


def get_global_registry() -> InputTransformRegistry:
    """Get the global transformation registry.

    Returns:
        The global InputTransformRegistry instance
    """
    return _global_registry


# Register common custom types
def register_common_types():
    """Register commonly-used Python types.

    This includes:
    - datetime.datetime
    - datetime.date
    - datetime.time
    - pathlib.Path
    - uuid.UUID
    - decimal.Decimal
    """
    from datetime import datetime, date, time
    from pathlib import Path
    from uuid import UUID
    from decimal import Decimal

    def _reader(py_type, read):
        return lambda value: value if isinstance(value, py_type) else read(value)

    def _datetime(text):  # (Python 3.10 doesn't read the Z that forms send)
        return datetime.fromisoformat(re.sub("[zZ]$", "+00:00", text))

    def _json_number(x):
        if not x.is_finite() or x.adjusted() > 308:  # more than a JSON number holds
            return str(x)
        number = int(x) if x == x.to_integral_value() else float(x)
        return str(x) if number in (float("inf"), float("-inf")) else number

    # datetime types
    _global_registry.register_type(
        datetime,
        to_json=lambda dt: dt.isoformat(),
        from_json=_reader(datetime, _datetime),
        ui_widget="datetime",
        json_schema_type="string",
        json_schema_format="date-time",
    )

    _global_registry.register_type(
        date,
        to_json=lambda d: d.isoformat(),
        from_json=_reader(date, date.fromisoformat),
        ui_widget="date",
        json_schema_type="string",
        json_schema_format="date",
    )

    _global_registry.register_type(
        time,
        to_json=lambda t: t.isoformat(),
        from_json=_reader(time, time.fromisoformat),
        ui_widget="time",
        json_schema_type="string",
        json_schema_format="time",
    )

    # Path
    _global_registry.register_type(
        Path,
        to_json=str,
        from_json=Path,
        json_schema_type="string",
    )

    # UUID
    _global_registry.register_type(
        UUID,
        to_json=str,
        from_json=_reader(UUID, UUID),
        json_schema_type="string",
        json_schema_format="uuid",
    )

    # Decimal
    _global_registry.register_type(
        Decimal,
        to_json=_json_number,
        from_json=lambda x: Decimal(str(x)),
        json_schema_type="number",
    )


# Auto-register common types on import
# (stdlib types only: an ImportError here is a bug, so it is not swallowed)
register_common_types()
_COMMON_HANDLERS = list(_global_registry._type_handlers.values())


def _mk_dflt_output_trans() -> Callable:
    """The function that converts results of registered types. qh converts those that are
    registered with qh, unless the user registered them, or a type nearer to them, with uf.
    """
    from qh.types import get_type_handler

    def leave(py_type, handler):
        qh_handler = get_type_handler(py_type)
        if qh_handler is None or qh_handler.python_type in _JSON_TYPES:
            return False
        if handler is None or any(handler is common for common in _COMMON_HANDLERS):
            return True
        handlers = _global_registry._type_handlers
        uf_type = next(x for x in py_type.__mro__ if handlers.get(x) is handler)
        return not issubclass(uf_type, qh_handler.python_type)

    return _global_registry._mk_output_trans(leave=leave)
