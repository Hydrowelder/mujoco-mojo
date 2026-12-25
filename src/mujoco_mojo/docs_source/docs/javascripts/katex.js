// typesets the math that arithmatex marks up, on every page including ones loaded by instant navigation
document$.subscribe(function () {
    renderMathInElement(document.body, {
        delimiters: [
            { left: "\\(", right: "\\)", display: false },
            { left: "\\[", right: "\\]", display: true },
        ],
    })
})
