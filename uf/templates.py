"""HTML template generation for uf web interface.

Provides functions to generate the web UI that lists functions and displays
RJSF forms for interacting with them.
"""

from html import escape
from typing import Optional
from collections.abc import Mapping

# What the page imports: ES modules at fixed versions, that share one copy of react
# (two of them break its hooks), of @rjsf/utils and of the packages these load.
_SHARED = (
    "deps=react@18.3.1,react-dom@18.3.1,@rjsf/utils@5.24.13,lodash-es@4.17.21,"
    "lodash@4.17.21,scheduler@0.23.2,react-is@18.3.1,jsonpointer@5.0.1,"
    "json-schema-merge-allof@0.8.1"
)
_JS_MODULES = {
    "react": "https://esm.sh/react@18.3.1",
    "react-dom": f"https://esm.sh/react-dom@18.3.1/client?{_SHARED}",
    "form": f"https://esm.sh/@rjsf/core@5.24.13?bundle&{_SHARED}",
    "validator": f"https://esm.sh/@rjsf/validator-ajv8@5.24.13?bundle&{_SHARED}",
}


def _function_list_html(function_specs: Mapping) -> str:
    """The items of the sidebar: the functions without a group, then each group under
    its name. Hidden functions are left out.

    >>> specs = dict(f={}, g={"group": "G", "title": "Gee"}, h={"hidden": True})
    >>> html = _function_list_html(specs)
    >>> [x for x in ("f", "Gee", "h") if f'"function-name">{x}<' in html]
    ['f', 'Gee']
    """
    groups = {None: []}
    for name in function_specs:
        spec = function_specs[name]
        if not spec.get("hidden"):
            groups.setdefault(spec.get("group") or None, []).append((name, spec))

    def item(name, spec):
        description = spec.get("description", f"Execute {name}")
        return f"""
        <div class="function-item" data-name="{escape(name)}">
            <div class="function-name">{escape(spec.get("title") or name)}</div>
            <div class="function-desc">{escape(description[:100])}</div>
        </div>
        """

    html = []
    for group, members in groups.items():
        if group:
            html.append(f'<h3 class="function-group">{escape(group)}</h3>')
        members.sort(key=lambda member: member[1].get("order", 0))
        html.extend(item(name, spec) for name, spec in members)
    return "\n".join(html)


def generate_index_html(
    function_specs: Mapping,
    *,
    page_title: str = "Function Interface",
    custom_css: Optional[str] = None,
    rjsf_theme: str = "default",
    base_url: str = "",
) -> str:
    """Generate HTML page with RJSF forms for functions.

    Creates a single-page application with:
    - Function list/navigation sidebar
    - RJSF form for selected function
    - Result display area
    - Uses React and RJSF from CDN (no build step required)

    Args:
        function_specs: Mapping from function names to their specs
        page_title: Title for the HTML page
        custom_css: Optional custom CSS to inject
        rjsf_theme: RJSF theme to use ('default', 'material-ui', 'semantic-ui')
        base_url: Base URL for API endpoints (default: where the page is)

    Returns:
        Complete HTML string for the web interface
    """
    func_list_html = _function_list_html(function_specs)

    custom_styles = custom_css or ""
    page_title = escape(page_title)
    # without a base_url, relative to the page: the app may be mounted under a path
    api_root = f"{base_url}/" if base_url else ""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{page_title}</title>

    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            display: flex;
            height: 100vh;
            overflow: hidden;
        }}

        #sidebar {{
            width: 300px;
            background: #f5f5f5;
            border-right: 1px solid #ddd;
            overflow-y: auto;
            padding: 20px;
        }}

        #main {{
            flex: 1;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }}

        #header {{
            background: #fff;
            border-bottom: 1px solid #ddd;
            padding: 20px 30px;
        }}

        #header h1 {{
            font-size: 24px;
            margin-bottom: 5px;
        }}

        #header .subtitle {{
            color: #666;
            font-size: 14px;
        }}

        #content {{
            flex: 1;
            overflow-y: auto;
            padding: 30px;
        }}

        .function-group {{
            margin: 20px 0 10px;
            font-size: 14px;
        }}

        .function-item {{
            background: white;
            border: 1px solid #ddd;
            border-radius: 6px;
            padding: 12px;
            margin-bottom: 10px;
            cursor: pointer;
            transition: all 0.2s;
        }}

        .function-item:hover {{
            background: #f0f0f0;
            border-color: #4CAF50;
        }}

        .function-item.active {{
            background: #4CAF50;
            color: white;
            border-color: #4CAF50;
        }}

        .function-name {{
            font-weight: 600;
            margin-bottom: 4px;
        }}

        .function-desc {{
            font-size: 12px;
            color: #666;
            line-height: 1.4;
        }}

        .function-item.active .function-desc {{
            color: rgba(255, 255, 255, 0.9);
        }}

        #form-container {{
            max-width: 800px;
        }}

        .form-section {{
            background: white;
            border: 1px solid #ddd;
            border-radius: 6px;
            padding: 20px;
            margin-bottom: 20px;
        }}

        .form-section h2 {{
            margin-bottom: 10px;
            font-size: 20px;
        }}

        .form-section .description {{
            color: #666;
            margin-bottom: 20px;
            line-height: 1.6;
        }}

        #result {{
            background: #f9f9f9;
            border: 1px solid #ddd;
            border-radius: 6px;
            padding: 20px;
            margin-top: 20px;
            display: none;
        }}

        #result.success {{
            background: #e8f5e9;
            border-color: #4CAF50;
        }}

        #result.error {{
            background: #ffebee;
            border-color: #f44336;
        }}

        #result h3 {{
            margin-bottom: 10px;
        }}

        #result pre {{
            background: white;
            padding: 15px;
            border-radius: 4px;
            overflow-x: auto;
            white-space: pre-wrap;
            word-wrap: break-word;
        }}

        .loading {{
            display: none;
            text-align: center;
            padding: 20px;
            color: #666;
        }}

        .loading.active {{
            display: block;
        }}

        button[type="submit"] {{
            background: #4CAF50;
            color: white;
            border: none;
            padding: 12px 24px;
            border-radius: 4px;
            font-size: 16px;
            cursor: pointer;
            transition: background 0.2s;
        }}

        button[type="submit"]:hover {{
            background: #45a049;
        }}

        {custom_styles}
    </style>
</head>
<body>
    <div id="sidebar">
        <h2 style="margin-bottom: 15px;">Functions</h2>
        {func_list_html}
    </div>

    <div id="main">
        <div id="header">
            <h1>{page_title}</h1>
            <div class="subtitle">Select a function from the sidebar to get started</div>
        </div>

        <div id="content">
            <div id="form-container"></div>
            <div id="loading" class="loading">Processing...</div>
            <div id="result"><h3></h3><pre></pre></div>
        </div>
    </div>

    <script type="module">
        import React, {{ useState, useEffect }} from '{_JS_MODULES["react"]}';
        import {{ createRoot }} from '{_JS_MODULES["react-dom"]}';
        import Form from '{_JS_MODULES["form"]}';
        import validator from '{_JS_MODULES["validator"]}';

        const root = createRoot(document.getElementById('form-container'));
        const resultDiv = document.getElementById('result');
        const loadingDiv = document.getElementById('loading');
        let currentFunction = null;

        function showResult(className, title, data) {{
            const text = data instanceof Error ? String(data) : JSON.stringify(data, null, 2);
            loadingDiv.classList.remove('active');
            resultDiv.className = className;
            resultDiv.querySelector('h3').textContent = title;
            resultDiv.querySelector('pre').textContent = text;
            resultDiv.style.display = 'block';
        }}

        function FunctionForm({{ funcName }}) {{
            const [spec, setSpec] = useState(null);
            const [loading, setLoading] = useState(true);

            useEffect(() => {{
                fetch(`{api_root}api/functions/${{encodeURIComponent(funcName)}}/spec`)
                    .then(res => res.json())
                    .then(setSpec)
                    .catch(err => console.error('Error loading spec:', err))
                    .finally(() => setLoading(false));
            }}, [funcName]);

            const handleSubmit = ({{ formData }}) => {{
                resultDiv.style.display = 'none';
                loadingDiv.classList.add('active');

                fetch(`{api_root}${{encodeURIComponent(funcName)}}`, {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify(formData)
                }})
                .then(res => {{
                    if (!res.ok) {{
                        return res.json().then(err => {{ throw err; }});
                    }}
                    return res.json();
                }})
                .then(data => ['success', 'Result', data], err => ['error', 'Error', err])
                .then(result => {{
                    // an answer that comes after another function was picked is not shown
                    if (funcName === currentFunction) showResult(...result);
                }});
            }};

            if (loading) {{
                return React.createElement('div', {{ className: 'loading active' }}, 'Loading form...');
            }}

            if (!spec?.schema) {{
                return React.createElement('div', null, 'Error loading function specification');
            }}

            // The title and the description are above the form, so not in it
            const {{ title, description, ...schema }} = spec.schema;

            return React.createElement('div', {{ className: 'form-section' }},
                React.createElement('h2', null, title || funcName),
                React.createElement('div', {{ className: 'description' }}, description || ''),
                React.createElement(Form, {{
                    schema: schema,
                    uiSchema: spec.uiSchema || {{}},
                    validator: validator,
                    onSubmit: handleSubmit
                }})
            );
        }}

        const items = document.querySelectorAll('.function-item');

        items.forEach(item => item.addEventListener('click', () => {{
            items.forEach(other => other.classList.toggle('active', other === item));
            resultDiv.style.display = 'none';
            loadingDiv.classList.remove('active');
            currentFunction = item.dataset.name;
            // (the key gives each function a form of its own)
            root.render(React.createElement(
                FunctionForm, {{ funcName: currentFunction, key: currentFunction }}
            ));
        }}));
    </script>
</body>
</html>"""

    return html


def generate_error_page(error_message: str, status_code: int = 500) -> str:
    """Generate a simple error page.

    Args:
        error_message: Error message to display
        status_code: HTTP status code

    Returns:
        HTML string for error page
    """
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Error {status_code}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            display: flex;
            align-items: center;
            justify-content: center;
            height: 100vh;
            margin: 0;
            background: #f5f5f5;
        }}
        .error-container {{
            background: white;
            padding: 40px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            text-align: center;
            max-width: 500px;
        }}
        h1 {{
            color: #f44336;
            margin-bottom: 20px;
        }}
        p {{
            color: #666;
            line-height: 1.6;
        }}
    </style>
</head>
<body>
    <div class="error-container">
        <h1>Error {status_code}</h1>
        <p>{error_message}</p>
    </div>
</body>
</html>"""
