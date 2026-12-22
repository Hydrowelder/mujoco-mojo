// moves the line with a page's last-updated time and authors from the end of the page to just under its title. the theme draws it after the page content, and a page's title is its first h1. a page the git plugins skip (the home page) has nothing to show in it, so the empty line is removed

const moveSourceFileUp = () => {
    for (const source of document.querySelectorAll(".md-content__inner > .md-source-file")) {
        if (!source.textContent?.trim()) {
            source.remove();
            continue;
        }
        const title = source.parentElement?.querySelector("h1");
        if (title && title.nextElementSibling !== source) title.after(source);
    }
};

moveSourceFileUp();
if (typeof document$ !== "undefined") document$.subscribe(moveSourceFileUp);
