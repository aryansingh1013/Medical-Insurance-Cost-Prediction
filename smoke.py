from streamlit.testing.v1 import AppTest
a = AppTest.from_file("app.py",default_timeout=90).run()
assert not a.exception
for page in ["Predict","Analytics","Performance"]:
    a.sidebar.radio[0].set_value(page).run()
    assert not a.exception
    if page=="Predict":
        a.button[0].click().run()
        assert len(a.metric)==3, a.exception
        print(a.metric[0].value)
        a.number_input[0].set_value(0.).run()
        a.button[0].click().run()
        assert a.error
    else:
        assert len(a.get("plotly_chart"))>=4
assert len(a.get("download_button"))==3
print("PASS")
a.sidebar.radio[0].set_value("Overview").run()
a.button[1].click().run()
assert len(a.tabs)==3
a.multiselect[0].set_value([]).run()
assert a.info
a.button[0].click().run()
assert len(a.get("plotly_chart"))==11 and not a.exception
a.sidebar.radio[0].set_value("Overview").run()
a.button[0].click().run()
assert a.sidebar.radio[0].value=="Predict"
print("Navigation and filters passed")
