import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    a = 10
    return (a,)


@app.cell
def _(a):
    print(a * 2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Ale jestesmy super
    """)
    return


if __name__ == "__main__":
    app.run()
