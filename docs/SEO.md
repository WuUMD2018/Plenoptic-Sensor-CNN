# Search discovery and GitHub Pages

The project overview is a static HTML page at the intended canonical URL:

[https://wuumd2018.github.io/Plenoptic-Sensor-CNN/](https://wuumd2018.github.io/Plenoptic-Sensor-CNN/)

`docs/index.html` and `docs/site.css` have no build step, runtime JavaScript, external fonts or analytics. The only script is descriptive JSON-LD. Existing GUI images are reused without changing scientific plots. README navigation links visitors to installation, evidence, training and the related conventional simulator.

## Publish and check

In repository **Settings → Pages**, select **Deploy from a branch**, branch **main**, folder **/docs**, then save. The `.nojekyll` file keeps this source as static files. Follow the deployment result to confirm the published URL; adding these files alone does not enable Pages. See [GitHub's publishing-source instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

After deployment, check that the home page, stylesheet, both screenshots and `sitemap.xml` return successfully. Inspect desktop and narrow-window layouts, keyboard focus, navigation and the browser's rendered metadata. Detailed Markdown documentation links intentionally open the rendered GitHub files, since this static site does not convert Markdown to HTML.

## Metadata and content

The page has a descriptive title and summary, one main heading, a logical heading structure, crawlable HTML links, descriptive image alternatives and explicit image dimensions. Text, titles and links describe the actual software rather than repeating search terms. See [Google's SEO Starter Guide](https://developers.google.com/search/docs/fundamentals/seo-starter-guide).

The canonical link, Open Graph URL and sitemap consistently name the project home page. Open Graph and Twitter Card fields provide a title, description and existing GUI screenshot for compatible sharing clients. A canonical URL is a preference signal, not a command to search engines. See [Google's canonical-URL documentation](https://developers.google.com/search/docs/crawling-indexing/consolidate-duplicate-urls).

The `SoftwareSourceCode` JSON-LD describes the public Python repository, its version, dependencies, upstream project and paper references. The two license links reflect the actual notice: CC0 for new contributions, MIT for inherited components. It makes no claims about ratings, reviews, experimental superiority or a Google rich-result entitlement. See [Schema.org's SoftwareSourceCode definition](https://schema.org/SoftwareSourceCode) and [Google's structured-data introduction](https://developers.google.com/search/docs/appearance/structured-data/intro-structured-data).

## Sitemap and indexing

The sitemap includes the single HTML overview URL. It omits fragments, images as standalone pages, raw Markdown and GitHub-hosted URLs. It does not fabricate a modification date or crawl frequency. Keep it aligned with any additional public HTML pages. Google recommends absolute URLs and canonical destinations in [its sitemap guidance](https://developers.google.com/search/docs/crawling-indexing/sitemaps/build-sitemap).

The owner can verify a URL-prefix property for the project URL in Google Search Console, submit `sitemap.xml`, and inspect the published URL. Verification or submission requires the owner's account; this source does not include a verification token or claim that either step has been completed. Publication and valid metadata do not guarantee indexing or a ranking position. See the [SEO Starter Guide](https://developers.google.com/search/docs/fundamentals/seo-starter-guide).

## Why there is no project-level robots.txt

Robots rules must live at the host root, here `https://wuumd2018.github.io/robots.txt`. A file in this repository's `docs/` directory would instead be served at `/Plenoptic-Sensor-CNN/robots.txt`, which is not the host-root robots file. This project does not alter the account-level site or the sibling repository's crawl policy. See [Google's robots.txt location rules](https://developers.google.com/crawling/docs/robots-txt/create-robots-txt).

If the owner controls the account-level Pages site, its root robots file can list this project's absolute sitemap URL. Absence of a project robots file does not itself prevent crawling. The overview includes no `noindex` instruction; host-level rules must still be checked after publication.

## Maintenance

When the site URL changes, update the canonical link, JSON-LD identifiers, Open Graph URL, social-image URLs, README overview link and sitemap together. Keep the visible results synchronized with `docs/cnn_validation/RESULTS.md`; preserve the synthetic-data, hardware and modal-basis limitations. Review README fragment links when headings change. Do not present SEO changes as model improvements or evidence of search-ranking gains.
