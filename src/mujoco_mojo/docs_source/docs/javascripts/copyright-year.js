// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// keeps the footer's copyright at the current year, on every page load including instant navigation
document$.subscribe(function () {
    document.querySelectorAll(".copyright-year").forEach(function (element) {
        element.textContent = new Date().getFullYear()
    })
})
