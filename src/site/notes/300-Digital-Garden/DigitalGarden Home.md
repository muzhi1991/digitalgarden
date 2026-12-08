---
{"dg-publish":true,"dg-path":"DigitalGarden Home.md","permalink":"/DigitalGarden Home/","title":"DigitalGarden Home","tags":["gardenEntry"],"created":"2024-12-10","updated":"2024-12-10","dg-note-properties":{"title":"DigitalGarden Home","created":"2024-12-10","updated":"2024-12-10"}}
---

# DigitalGarden Home
## 开始

重启一下个人博客，很久没有写新东西了。上一次写博客还是 2019 年，一转眼 5 年过去了，无论是个人生活还是技术上变化真的太大，这五年感觉真是恍如隔世的感觉。这次把个人网站从 Hexo 迁移到 “Obsidian + DigitalGarden” 的形式，也希望分享一些新的东西。
这算是一个题记吧。首先，会把历史的博客文章内容整理恢复一下，内容其实都在互联网上 (以 [github pages](https://muzhi1991.github.io/) 的形式)，主要是把 Broken 的 link 修复起来。其次，会写个文章讲讲建站的过程，这个比较简单，也是希望能一直维护下去，毕竟大道至简。最后，就是分享这些年的所见，所学，所思，把积攒的内容整理整理，分享一下。So，That's It.

```base
filters:
  and:
    - 'note["dg-publish"] == true'
    - 'note["dg-home"] != true'
formulas:
  year: 'if(created, date(created).year, "")'
views:
  - type: list
    name: "文章归档"
    groupBy:
      property: formula.year
      direction: DESC
    sort:
      - property: created
        direction: DESC
    order:
      - file.name
```
